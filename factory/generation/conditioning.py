"""AF-NEURAL (AFGEN) — CONDITIONING RECIPES.

A *recipe* is a named, hashable declaration of what an image-to-3D
model will be shown: which source view fills which conditioning slot,
what is matted out of the alpha, the canvas size, the resampling
filter, and the subject margin. It must be possible to read a recipe
and know exactly what the model saw **without running it**, which is
why every recipe carries its own images' SHA-256 and a
`recipe_digest` over the whole declaration.

WHY THIS IS A SEPARATE ORGAN

N1 fed the model one thing and could not afterwards say why the result
looked as it did, because "what was shown" was implicit in whichever
code path had run. A sweep that varies conditioning needs conditioning
to be a first-class, comparable, hashable object. That is all this
module is.

PROVIDER NEUTRALITY

Nothing here names a model, a vendor or a setting. Slots are named
`front` / `left` / `back` / `right`, which is a description of a
camera, not of a product. Generator parameters do not appear in this
module at all.

THE ONE DOOR TO A PIXEL

    factory.rc1.reference.build_package_from_manifest(...)

`assets/` is never globbed and `MANIFEST.json` is never read directly,
on any code path. Every recipe records, by hash, that the
EXCLUDED_FROM_DESIGN_TARGET image was not an input.

REFERENCE AUTHORITY IS A CONTRACT, NOT A LABEL

`PRIMARY` is the concept sheet / turnaround package and nothing else.
The 1254x1254 head portrait is `SECONDARY_REFERENCE_EXPERIMENT`: it
carries `may_auto_promote: false`, recorded here at the moment the
recipe is built, where it cannot be reconstructed later. It does not
change canonical authority and it is judged against the primary
turnaround, never against itself.

THE GREEN TRAP — inherited verbatim and not negotiable

The eyes, the tiara gems, the necklace pendant and the smoke are ALL
saturated green and are NOT separable by colour. **No step in this
module thresholds hue.** Accessory regions come from the COMMITTED
AF-RC1G mask layers, which were themselves found by brightness,
texture, component and position.

WHAT THE MEASUREMENT ACTUALLY SAID ABOUT ACCESSORIES

The wave design expected the gold ear hoops to be *inside* the
conditioning alpha and therefore removable. They are not. Measured on
the committed masks, the `occluders` diagnostic layer and the
`subject` layer are **disjoint in every view**:

    sheet_closeup   occluders 30974 px   inside subject 0   inside filled 0
    sheet_profile   occluders  1572 px   inside subject 0   inside filled 0
    sheet_front     occluders  2784 px   inside subject 0   inside filled 0

so an accessory matte over the subject alpha removes **zero pixels**.
`R3-clean` is therefore emitted with its removal counted at 0 and
`equivalent_to_recipe` naming `R2-hires-mv`, rather than pretending a
cut happened. What the accessories actually do to the conditioning is
the opposite of what was assumed: they carve hoop-shaped **notches out
of the head outline**. Closing those notches would mean painting alpha
over pixels that are gold hoop, not head — inventing reference pixels
— so this module does not do it, and says so instead.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from factory.generation.reference import (
    ReferencePackError,
    dilate,
    fill_holes,
    head_stability_calibration,
    label_components,
    open_reference,
    sheet_rgb,
    write_rgba_png,
)
from factory.rc1 import reference as REF
from factory.rc1.contracts import RC1Error, digest, file_digest
from factory.rc1.pngio import read_png, write_png
from factory.rc1.silhouette import iou
from factory.rc1g import silhouettes as SIL
from factory.rc1g import views as VIEWREG
from factory.rc1g.contracts import MaskKind, ViewId

CONDITIONING_VERSION = "afgen-conditioning-0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The conditioning slots a multi-view shape model understands, in the
#: order the upstream preprocessor documents. Recorded rather than
#: assumed; see `providers/*/reference_input.SLOT_CONVENTION` for the
#: derivation of what `left` means.
SLOTS = ("front", "left", "back", "right")

#: Reference authority. Two values, and they are not interchangeable.
PRIMARY = "PRIMARY"
SECONDARY_EXPERIMENT = "SECONDARY_REFERENCE_EXPERIMENT"

#: The SECONDARY head portrait, pinned by hash. Named by HASH and not
#: by filename, because the filename is a download artefact.
SECONDARY_PORTRAIT_SHA256 = (
    "1ef4c3b1fd66a4f25c6aa9f355de888e89469967b2a83e77cd87fcbe31fac112")

#: The image that may never be an input, restated so the proof each
#: recipe makes is checkable without re-reading the manifest.
EXCLUDED_SHA256 = ("9eac8bfff422355f8a9bb8c599680ac5e9b60a18632679d"
                   "4142985cf732cdf2c")

#: The square canvas the padded recipes place their subject on. Square
#: because a multi-view set must not change aspect between slots, and
#: 512 because it is above every source crop's largest dimension
#: (460 px), so no slot is ever *upsampled* past its own detail.
CANVAS_SIZE = 512

#: The share of the canvas left empty on every side. A subject that
#: touches the frame gives a shape model no cue about where the object
#: ends, which is the one thing a padded canvas is for.
SUBJECT_MARGIN = 0.08

#: Aspect-preserving separable linear ("triangle") resampling, with the
#: kernel widened by the downscale factor so a reduction averages the
#: pixels it discards instead of point-sampling them. Deterministic,
#: pure numpy, no ringing, and alpha stays inside [0, 1] — which a
#: Lanczos kernel does not guarantee.
RESAMPLING_FILTER = "triangle-area"

#: The five recipes this lane builds, in emission order.
RECIPE_IDS = ("R0-n1-control", "R1-pack-mv", "R2-hires-mv", "R3-clean",
              "R4-portrait")


class ConditioningError(RC1Error):
    """A conditioning recipe could not be built defensibly."""


# ---------------------------------------------------------------------
# Deterministic resampling
# ---------------------------------------------------------------------


def _axis_weights(src: int, dst: int) -> tuple:
    """Separable triangle-filter taps for one axis. `(index, weight)`.

    The kernel's support is `max(1.0, src / dst)`, so a 3x reduction
    averages a 3-pixel neighbourhood rather than picking one pixel out
    of every three. Weights are normalised per output sample, so a
    constant image resamples to exactly that constant.
    """
    if src < 1 or dst < 1:
        raise ConditioningError(
            f"cannot resample a {src}-px axis to {dst} px")
    scale = src / float(dst)
    support = max(1.0, scale)
    centres = (np.arange(dst) + 0.5) * scale
    half = int(np.ceil(support))
    offsets = np.arange(-half, half + 1)
    index = np.floor(centres)[:, None].astype(np.int64) + offsets[None, :]
    distance = np.abs((index + 0.5) - centres[:, None]) / support
    weight = np.maximum(0.0, 1.0 - distance)
    index = np.clip(index, 0, src - 1)
    total = weight.sum(axis=1, keepdims=True)
    if not np.all(total > 0):
        raise ConditioningError("a resampling row summed to zero weight")
    return index, weight / total


def resample(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resample `(H, W)` or `(H, W, C)` to `(height, width)`.

    Float64 throughout, separable, and independent of iteration order.
    """
    array = np.asarray(image, dtype=np.float64)
    squeeze = array.ndim == 2
    if squeeze:
        array = array[:, :, None]
    if array.ndim != 3:
        raise ConditioningError(
            f"resample takes (H, W) or (H, W, C); got {array.shape}")
    rows, weights = _axis_weights(array.shape[0], height)
    array = np.einsum("ij,ijkc->ikc", weights, array[rows])
    cols, weights = _axis_weights(array.shape[1], width)
    array = np.einsum("ij,kijc->kic", weights, array[:, cols])
    return array[:, :, 0] if squeeze else array


def place_on_canvas(rgb: np.ndarray, alpha: np.ndarray, *,
                    canvas: int = CANVAS_SIZE,
                    margin: float = SUBJECT_MARGIN) -> tuple:
    """Scale a crop so its SUBJECT fills the canvas, then pad. No stretch.

    The scale is one number for both axes — the aspect ratio of the
    source is preserved exactly, so nothing is stretched. The subject's
    own alpha bounding box is what is fitted, not the crop rectangle:
    two views cropped with different amounts of empty margin must still
    put the head at the same size, or a multi-view set is asking the
    model to reconcile two different cameras.

    Returns `(rgb_uint8, alpha_uint8, record)`.
    """
    colour = np.asarray(rgb)
    if colour.dtype != np.uint8:
        raise ConditioningError("place_on_canvas takes 8-bit colour")
    mask = np.asarray(alpha, dtype=bool)
    if mask.shape != colour.shape[:2]:
        raise ConditioningError(
            f"alpha is {mask.shape}, colour is {colour.shape[:2]}")
    if not mask.any():
        raise ConditioningError("cannot frame an empty subject")
    if not 0.0 <= margin < 0.5:
        raise ConditioningError(f"margin {margin} is not in [0, 0.5)")

    ys, xs = np.nonzero(mask)
    box = {"x0": int(xs.min()), "x1": int(xs.max()) + 1,
           "y0": int(ys.min()), "y1": int(ys.max()) + 1}
    box_w = box["x1"] - box["x0"]
    box_h = box["y1"] - box["y0"]
    usable = canvas * (1.0 - 2.0 * margin)
    scale = min(usable / box_w, usable / box_h)

    out_h = max(1, int(round(colour.shape[0] * scale)))
    out_w = max(1, int(round(colour.shape[1] * scale)))
    scaled_rgb = resample(colour.astype(np.float64) / 255.0, out_h, out_w)
    scaled_alpha = resample(mask.astype(np.float64), out_h, out_w)

    # Centre the SUBJECT box, not the crop.
    cx = (box["x0"] + box["x1"]) * 0.5 * (out_w / colour.shape[1])
    cy = (box["y0"] + box["y1"]) * 0.5 * (out_h / colour.shape[0])
    ox = int(round(canvas * 0.5 - cx))
    oy = int(round(canvas * 0.5 - cy))

    out_rgb = np.zeros((canvas, canvas, 3), dtype=np.float64)
    out_alpha = np.zeros((canvas, canvas), dtype=np.float64)
    src_y0, src_x0 = max(0, -oy), max(0, -ox)
    dst_y0, dst_x0 = max(0, oy), max(0, ox)
    copy_h = min(out_h - src_y0, canvas - dst_y0)
    copy_w = min(out_w - src_x0, canvas - dst_x0)
    if copy_h <= 0 or copy_w <= 0:
        raise ConditioningError(
            "the scaled subject landed entirely outside the canvas")
    out_rgb[dst_y0:dst_y0 + copy_h, dst_x0:dst_x0 + copy_w] = \
        scaled_rgb[src_y0:src_y0 + copy_h, src_x0:src_x0 + copy_w]
    out_alpha[dst_y0:dst_y0 + copy_h, dst_x0:dst_x0 + copy_w] = \
        scaled_alpha[src_y0:src_y0 + copy_h, src_x0:src_x0 + copy_w]

    # Matted-out colour is zeroed rather than left showing, so a
    # consumer that ignores alpha still never sees backdrop.
    out_rgb = out_rgb * out_alpha[:, :, None]
    colour_u8 = np.rint(np.clip(out_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    alpha_u8 = np.rint(np.clip(out_alpha, 0.0, 1.0) * 255.0).astype(np.uint8)

    clipped = int((out_h * out_w) - (copy_h * copy_w))
    record = {
        "canvas": [canvas, canvas],
        "margin": margin,
        "resampling_filter": RESAMPLING_FILTER,
        "source_size": [int(colour.shape[1]), int(colour.shape[0])],
        "scaled_size": [out_w, out_h],
        "scale": round(float(scale), 6),
        "subject_bbox_in_source": box,
        "subject_bbox_px": [box_w, box_h],
        "offset": [ox, oy],
        "source_pixels_clipped_by_canvas": clipped,
        "subject_coverage": round(
            float((alpha_u8 > 127).sum()) / float(canvas * canvas), 6),
        "stretched": False,
        "note": ("one scale factor for both axes, so the aspect ratio "
                 "is exact; the SUBJECT's alpha bounding box is what is "
                 "fitted, so the head is the same size in every slot"),
    }
    return colour_u8, alpha_u8, record


# ---------------------------------------------------------------------
# The one door, and the two authorities behind it
# ---------------------------------------------------------------------


def open_package(*, repo_root=None, campaign: str) -> dict:
    """The AF-RC1 reference package, opened through the one door.

    Returns the package, the derived rights, the permitted PRIMARY
    design targets and the excluded entries — the last as PROOF, never
    as an input.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    manifest = root / "assets" / "reference" / "lord-beeruz" / "MANIFEST.json"
    registry_path = root / "assets" / "REGISTRY.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    rights = REF.derive_rights_from_registry(
        registry, "lord-beeruz-references",
        ["assets/REGISTRY.json",
         "assets/reference/lord-beeruz/MANIFEST.json"])
    package = REF.build_package_from_manifest(
        manifest, rights, campaign=campaign)
    targets = REF.design_target_views(package)
    excluded = REF.excluded_views(package)
    excluded_hashes = {entry["sha256"] for entry in excluded}
    if not excluded_hashes:
        raise ConditioningError(
            "the reference package lists no EXCLUDED_FROM_DESIGN_TARGET "
            "entry, so no recipe built from it can prove the exclusion "
            "held")
    if EXCLUDED_SHA256 not in excluded_hashes:
        raise ConditioningError(
            f"the tracked package no longer carries the excluded image "
            f"{EXCLUDED_SHA256[:8]}…; the proof every recipe is "
            f"required to make cannot be made")
    if excluded_hashes & {entry["sha256"] for entry in targets}:
        raise ConditioningError(
            "an EXCLUDED_FROM_DESIGN_TARGET entry reached the permitted "
            "design targets; the AF-RC1 exclusion gate did not hold")
    return {
        "package": package,
        "rights": dict(rights),
        "targets": targets,
        "excluded": excluded,
        "excluded_hashes": sorted(excluded_hashes),
        "package_digest": REF.package_digest(package),
        "root": Path(package["root"]),
        "manifest_path": manifest,
        "registry_path": registry_path,
    }


def secondary_entry(opened: dict, sha256: str = SECONDARY_PORTRAIT_SHA256):
    """The SECONDARY reference entry, by HASH, with every refusal first.

    Deliberately NOT reached through `design_target_views`: that gate
    returns PRIMARY entries only and must keep doing so. A SECONDARY
    entry is legible here because the wave authorised exactly one
    experiment on it, and it arrives stamped so nothing downstream can
    mistake it for canonical authority.
    """
    if sha256 in set(opened["excluded_hashes"]):
        raise ConditioningError(
            f"{sha256[:8]}… is EXCLUDED_FROM_DESIGN_TARGET and may "
            f"never be an input on any code path")
    matches = [entry for entry in opened["package"]["entries"]
               if entry["sha256"] == sha256 and not entry.get("duplicate_of")]
    if len(matches) != 1:
        raise ConditioningError(
            f"expected exactly one non-duplicate package entry carrying "
            f"{sha256[:8]}…, found {len(matches)}")
    entry = matches[0]
    if entry["classification"] != "SECONDARY":
        raise ConditioningError(
            f"{entry['path']!r} is classified "
            f"{entry['classification']!r}; this accessor exists only "
            f"for the authorised SECONDARY experiment and will not "
            f"launder an entry of another class")
    path = opened["root"] / entry["path"]
    actual = file_digest(path)
    if actual != entry["sha256"]:
        raise ConditioningError(
            f"{entry['path']!r} hashes to {actual} on disk but the "
            f"tracked manifest declares {entry['sha256']}")
    return entry, path


# ---------------------------------------------------------------------
# Source views
# ---------------------------------------------------------------------


def frozen_view(opened: dict, view: ViewId, *, refill_holes: bool) -> dict:
    """A FROZEN AF-RC1G head view: its crop, and the COMMITTED subject mask.

    The mask is read, never re-extracted. `refill_holes` reproduces the
    nine-view pack's alpha (interior holes re-added); leaving it off
    reproduces the raw committed subject, which is what N1's fallback
    pack emitted. The two differ by single-digit pixel counts and the
    difference is recorded rather than smoothed over.
    """
    view = ViewId(view)
    box = VIEWREG.view_crop(view)
    colour = sheet_u8(opened)[
        box["y0"]:box["y1"], box["x0"]:box["x1"], :3]
    loaded = SIL.load_masks(view)
    subject = loaded["masks"][MaskKind.SUBJECT.value]
    alpha = fill_holes(subject) if refill_holes else subject
    if alpha.shape != colour.shape[:2]:
        raise ConditioningError(
            f"{view.value}: mask is {alpha.shape}, crop is "
            f"{colour.shape[:2]}")
    return {
        "view_id": view.value,
        "crop": dict(box),
        "rgb": colour,
        "alpha": alpha,
        "alpha_source": (
            "the COMMITTED factory/rc1g SUBJECT mask"
            + (", interior holes refilled" if refill_holes else
               ", exactly as committed")),
        "alpha_evidence": {
            "mask_sha256": SIL.mask_digest(view, MaskKind.SUBJECT),
            "silhouettes_version": loaded["sidecar"].get(
                "silhouettes_version"),
            "subject_px": int(subject.sum()),
            "alpha_px": int(alpha.sum()),
            "interior_holes_refilled_px": int(alpha.sum() - subject.sum()),
            "uncertain_px_left_out": int(
                loaded["masks"][MaskKind.UNCERTAIN.value].sum()),
            "green_trap": ("no hue threshold is involved: AF-RC1G finds "
                           "the head positively as the largest purple "
                           "region and never separates the eyes, gems, "
                           "pendant or smoke by colour"),
        },
        "occluder_layer": loaded["diagnostics"]["occluders"],
        "excluded_layer": loaded["masks"][MaskKind.EXCLUDED.value],
    }


_SHEET_CACHE: dict = {}
_SHEET_RGB_CACHE: dict = {}


def opened_reference(opened: dict) -> dict:
    """`open_reference()` for the same repo root, computed once.

    `sheet_rgb` needs the AF-RC1G-verified sheet handle rather than the
    AF-RC1 package, and decoding a 2.3 MB PNG five times to build five
    recipes is pure waste with no evidentiary value.
    """
    key = str(opened["manifest_path"])
    if key not in _SHEET_CACHE:
        _SHEET_CACHE[key] = open_reference(
            repo_root=opened["manifest_path"].parents[3],
            manifest_path=opened["manifest_path"],
            registry_path=opened["registry_path"],
            campaign=opened["package"]["campaign"])
    return _SHEET_CACHE[key]


def sheet_rgb_cached(opened: dict) -> np.ndarray:
    """The verified PRIMARY sheet as float RGB, decoded once.

    Decoding a 2.3 MB PNG once per recipe is pure waste with no
    evidentiary value: `open_reference` re-hashes the bytes on the
    first read, and they cannot change underneath one build.
    """
    key = str(opened["manifest_path"])
    if key not in _SHEET_RGB_CACHE:
        _SHEET_RGB_CACHE[key] = sheet_rgb(opened_reference(opened))
    return _SHEET_RGB_CACHE[key]


def sheet_u8(opened: dict) -> np.ndarray:
    """The verified PRIMARY sheet as 8-bit RGB."""
    return np.rint(sheet_rgb_cached(opened) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------
# Accessory matting — measured, never assumed
# ---------------------------------------------------------------------

#: THE KEEP RULE, and why it is topological rather than positional.
#:
#: The forehead tiara must survive an accessory matte: it is Beeruz
#: identity and it is the one accessory the model already reconstructs
#: well. An earlier draft of this module expressed that as a rectangle
#: of the subject's bounding box, and the measurement refused it — in
#: the frontal views the upper 40% of the subject bbox is TWO separate
#: runs, the two ears, with the crown gap between them, so the "forehead
#: region" of the bbox contains no subject pixel at all. A rectangle
#: there was a guess dressed as an anatomy statement.
#:
#: So the rule is the one AF-RC1G already states, made checkable:
#: *jewelry INSIDE the head outline is kept; jewelry outside it goes.*
#: A component is KEPT when it is ENCLOSED — every pixel of its own
#: one-pixel dilation ring lies in the subject. A motif worn on the
#: forehead is enclosed by the head; a hoop hanging off an ear is not.
#: No coordinate, no fraction, no hue.
KEEP_RULE = ("an occluder component is KEPT when it is ENCLOSED by the "
             "subject — every pixel of its own 1-px dilation ring lies "
             "inside the alpha. A motif worn on the head is enclosed; a "
             "hoop hanging off an ear is not. This is AF-RC1G's own "
             "'jewelry inside the head outline' policy, made checkable, "
             "and it uses no coordinate, no fraction and no hue.")


def is_enclosed(component: np.ndarray, alpha: np.ndarray) -> bool:
    """Is `component` surrounded by `alpha` on every side?

    The component's own pixels are excluded from the test, so a
    component that sits in a hole of the subject counts as enclosed
    even though the subject does not cover it.
    """
    comp = np.asarray(component, dtype=bool)
    if not comp.any():
        return False
    ring = dilate(comp, 1.0) & ~comp
    if not ring.any():
        return False
    return not bool((ring & ~np.asarray(alpha, dtype=bool)).any())


def accessory_matte(view_record: dict) -> dict:
    """What an accessory matte would remove from this view's alpha.

    Measured, component by component, from the COMMITTED `occluders`
    diagnostic layer — a layer AF-RC1G derived by brightness, texture,
    component and position. Nothing here looks at hue.

    Returns the new alpha plus the numbers behind it. On the tracked
    masks the answer is **zero pixels**, because `occluders` and
    `subject` are disjoint; that is reported as a measurement rather
    than hidden behind an unchanged image.
    """
    alpha = np.asarray(view_record["alpha"], dtype=bool)
    occluders = np.asarray(view_record["occluder_layer"], dtype=bool)
    ys, xs = np.nonzero(alpha)
    sx0, sx1 = int(xs.min()), int(xs.max())
    sy0, sy1 = int(ys.min()), int(ys.max())
    span_x = max(sx1 - sx0, 1)
    span_y = max(sy1 - sy0, 1)

    labels, sizes = label_components(occluders)
    removed = np.zeros(alpha.shape, dtype=bool)
    components = []
    for label in range(1, len(sizes)):
        if sizes[label] <= 0:
            continue
        comp = labels == label
        cys, cxs = np.nonzero(comp)
        nx = float((cxs.mean() - sx0) / span_x)
        ny = float((cys.mean() - sy0) / span_y)
        overlap = int((comp & alpha).sum())
        keep = is_enclosed(comp, alpha) if overlap else False
        if not keep:
            removed |= comp & alpha
        if overlap or int(comp.sum()) >= 100:
            components.append({
                "area_px": int(comp.sum()),
                "bbox": {"x0": int(cxs.min()), "x1": int(cxs.max()),
                         "y0": int(cys.min()), "y1": int(cys.max())},
                "centroid_in_subject_bbox": [round(nx, 4), round(ny, 4)],
                "overlaps_alpha_px": overlap,
                "enclosed_by_subject": bool(keep),
                "decision": ("KEPT: enclosed by the subject, so it is "
                             "worn ON the head" if keep else
                             "REMOVE its overlap with the alpha, if any"),
            })
    components.sort(key=lambda item: (-item["area_px"], item["bbox"]["x0"]))

    new_alpha = alpha & ~removed
    removed_px = int(removed.sum())
    return {
        "alpha": new_alpha,
        "changed": removed_px > 0,
        "measurement": {
            "method": ("subtract the COMMITTED AF-RC1G `occluders` "
                       "diagnostic layer, component by component, from "
                       "the subject alpha. " + KEEP_RULE),
            "keep_rule": KEEP_RULE,
            "occluder_layer_px": int(occluders.sum()),
            "occluder_components": len(components),
            "occluder_px_inside_alpha": int((occluders & alpha).sum()),
            "removed_px": removed_px,
            "alpha_px_before": int(alpha.sum()),
            "alpha_px_after": int(new_alpha.sum()),
            "coverage_before": round(float(alpha.mean()), 6),
            "coverage_after": round(float(new_alpha.mean()), 6),
            "components": components[:12],
            "finding": (
                "ZERO pixels are removable: the committed `occluders` "
                "layer and the committed `subject` layer are DISJOINT, "
                "so the hoops, the lit joint and the smoke plume are "
                "already at alpha 0 before this step runs. What the "
                "accessories actually do is carve hoop-shaped NOTCHES "
                "out of the head outline. Closing those notches would "
                "mean painting alpha over pixels that are gold hoop and "
                "not head — inventing reference pixels — so this module "
                "refuses to, and records the finding instead."
                if removed_px == 0 else
                f"{removed_px} px removed from the subject alpha"),
        },
    }


# ---------------------------------------------------------------------
# The SECONDARY portrait — derived, and fail-closed
# ---------------------------------------------------------------------


def portrait_alpha(rgb: np.ndarray, calibration: dict) -> dict:
    """Cut the SECONDARY portrait, and refuse unless it is stable enough.

    The recipe is AF-RC1G's own head recipe, called through
    `generation.reference.derived_head_alpha` rather than
    reimplemented, and the bar is AF-RC1G's own: *a derived head cut is
    accepted only if it is at least as stable, across the recorded
    backdrop ambiguity band, as the least stable head crop AF-RC1G
    already accepted.*

    Fail-closed. A refused cut returns `accepted: False` with every
    number behind the refusal, and the recipe that asked for it is
    emitted as refused rather than shipping a guess.
    """
    array = np.asarray(rgb, dtype=np.float64)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ConditioningError("portrait_alpha takes an (H, W, 3) image")
    height, width = array.shape[:2]
    box = {"x0": 0, "x1": width, "y0": 0, "y1": height,
           "width": width, "height": height}
    from factory.generation.reference import derived_head_alpha

    try:
        alpha, ok, evidence = derived_head_alpha(
            array[:, :, :3], box, calibration=calibration)
    except (ReferencePackError, SIL.SilhouetteExtractionError) as exc:
        return {
            "alpha": None,
            "accepted": False,
            "evidence": {
                "failures": [f"{type(exc).__name__}: {exc}"],
                "stability_floors": calibration["floors"],
                "rule": calibration["rule"],
            },
        }
    evidence = dict(evidence)
    evidence["rule"] = calibration["rule"]
    evidence["floors_measured_on"] = calibration["measured_on"]
    return {"alpha": alpha, "accepted": bool(ok), "evidence": evidence}


# ---------------------------------------------------------------------
# Recipes
# ---------------------------------------------------------------------


def _emit_slot(out_dir: Path, recipe_id: str, slot: str,
               rgb: np.ndarray, alpha: np.ndarray) -> dict:
    path = out_dir / f"{recipe_id}_{slot}_rgba.png"
    write_rgba_png(path, rgb, alpha)
    info = read_png(path)
    return {
        "path": path.name,
        "sha256": file_digest(path),
        "bytes": path.stat().st_size,
        "size": [int(info.shape[1]), int(info.shape[0])],
        "channels": int(info.shape[2]),
        "alpha_coverage": round(
            float((np.asarray(alpha) > 127).mean())
            if np.asarray(alpha).dtype == np.uint8
            else float(np.asarray(alpha, dtype=bool).mean()), 6),
    }


def _recipe_digest(record: dict) -> str:
    """The whole declaration, images and their own hashes included.

    Two recipes carrying the same digest showed the model the same
    thing. That is the only claim this number makes.
    """
    return digest({k: v for k, v in record.items()
                   if k != "recipe_digest"})


def build_recipes(out_dir, *, repo_root=None,
                  campaign: str = "afgen-n2-conditioning-sweep",
                  pack: dict | None = None,
                  pack_root=None) -> dict:
    """Build every recipe and write `recipes.json`.

    `pack` is the REAL nine-view reference pack, already built by
    `factory.generation.reference.build_pack()`; `pack_root` is the
    directory holding its PNGs. `R1-pack-mv` is the only recipe that
    needs it, and it is passed in rather than built here so that a
    caller can record the pack's own freshly-computed digest.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opened = open_package(repo_root=repo_root, campaign=campaign)
    proof = {
        "door": ("factory.rc1.reference.build_package_from_manifest -> "
                 "design_target_views"),
        "package_digest": opened["package_digest"],
        "package_digest_note": (
            "rc1.reference records package['root'] as an ABSOLUTE path, "
            "so this digest is a function of WHERE it was computed. Two "
            "byte-identical packages built in different worktrees do not "
            "share it. Compare packs field by field, never by this "
            "number alone."),
        "excluded_hashes": list(opened["excluded_hashes"]),
        "excluded_proven_absent": True,
        "assets_never_globbed": True,
    }
    recipes: dict = {}
    for recipe_id in RECIPE_IDS:
        recipes[recipe_id] = _build_one(
            recipe_id, out_dir, opened, pack=pack, pack_root=pack_root)
        recipes[recipe_id]["reference_gate"] = dict(proof)
        recipes[recipe_id]["recipe_digest"] = _recipe_digest(
            recipes[recipe_id])

    document = {
        "schema_version": CONDITIONING_VERSION,
        "campaign": campaign,
        "canvas_policy": {
            "canvas": [CANVAS_SIZE, CANVAS_SIZE],
            "margin": SUBJECT_MARGIN,
            "resampling_filter": RESAMPLING_FILTER,
            "applies_to": ["R2-hires-mv", "R3-clean", "R4-portrait"],
            "not_applied_to": ["R0-n1-control", "R1-pack-mv"],
            "why": ("R0 must be BYTE-REPRODUCIBLE against N1's pack, so "
                    "it is emitted at the source crop size with the "
                    "committed mask and nothing changed. R1 is held at "
                    "the same size so that R1 vs R0 isolates the PACK "
                    "and not the canvas."),
        },
        "rights": dict(opened["rights"]),
        "rights_note": (
            "TWO SEPARATE GATES. Authorisation to run a generator on our "
            "own source art says nothing about whether the produced "
            "character may be sold. A high similarity score never "
            "overrides the originality constraint."),
        "reference_authority": {
            "PRIMARY": ("the Lord Beeruz concept sheet / turnaround "
                        "package, and nothing else"),
            SECONDARY_EXPERIMENT: (
                "the 1254x1254 head portrait. Does not change canonical "
                "authority, cannot auto-promote, and is judged against "
                "the primary turnaround rather than against itself."),
        },
        "green_trap": ("no step in this module thresholds hue. The eyes, "
                       "tiara gems, necklace pendant and smoke are all "
                       "saturated green and are not separable by colour."),
        "recipes": recipes,
    }
    path = out_dir / "recipes.json"
    path.write_bytes(
        (json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False)
         + "\n").encode("utf-8"))
    return document


def _build_one(recipe_id: str, out_dir: Path, opened: dict, *,
               pack: dict | None, pack_root) -> dict:
    if recipe_id == "R0-n1-control":
        return _r0_control(out_dir, opened)
    if recipe_id == "R1-pack-mv":
        return _r1_pack(out_dir, opened, pack, pack_root)
    if recipe_id == "R2-hires-mv":
        return _r2_hires(out_dir, opened)
    if recipe_id == "R3-clean":
        return _r3_clean(out_dir, opened)
    if recipe_id == "R4-portrait":
        return _r4_portrait(out_dir, opened)
    raise ConditioningError(f"unknown recipe {recipe_id!r}")


def _r0_control(out_dir: Path, opened: dict) -> dict:
    """N1's fallback multi-view pack, reproduced exactly.

    `SHEET_FRONT` -> `front`, `SHEET_PROFILE` -> `left`, 170x182, the
    committed AF-RC1G subject masks, nothing changed. This is the
    CONTROL row: without it no other row on the board is measurable.
    """
    images, slots = {}, {}
    for slot, view in (("front", ViewId.SHEET_FRONT),
                       ("left", ViewId.SHEET_PROFILE)):
        record = frozen_view(opened, view, refill_holes=False)
        images[slot] = _emit_slot(out_dir, "R0-n1-control", slot,
                                  record["rgb"], record["alpha"])
        slots[slot] = _slot_record(record, resized=None)
    return {
        "recipe_id": "R0-n1-control",
        "what": ("N1's fallback multi-view pack, byte-reproduced: the "
                 "turnaround frontal and the character's LEFT profile at "
                 "their native 170x182, with the committed AF-RC1G "
                 "subject masks and nothing changed."),
        "isolates": ("CONTROL. Reproduces N1-A. Without this row no "
                     "claim made by any other row is measurable."),
        "reference_authority": PRIMARY,
        "may_auto_promote": False,
        "source": "the FROZEN AF-RC1G head crops of the PRIMARY sheet",
        "canvas": None,
        "resampling_filter": None,
        "margin": None,
        "alpha_cut": True,
        "alpha_cut_reason": ("the committed AF-RC1G subject mask, "
                             "exactly as N1 emitted it"),
        "accessory_matte": None,
        "slots": slots,
        "slots_absent": _slots_absent(slots),
        "images": images,
    }


def _r1_pack(out_dir: Path, opened: dict, pack, pack_root) -> dict:
    """The same two slots, sourced from the REAL nine-view pack.

    The pack is rebuilt from tracked code and tracked assets by the
    caller; `builds/` is gitignored and N1's copy does not exist in a
    lane worktree. Its own freshly-computed digest is recorded, never
    N1's.
    """
    if pack is None or pack_root is None:
        raise ConditioningError(
            "R1-pack-mv needs the nine-view reference pack; build it "
            "with factory.generation.reference.build_pack() and pass it "
            "in, so the digest recorded is the one this run computed")
    pack_root = Path(pack_root)
    by_view = {view["view"]: view for view in pack["views"]}
    images, slots = {}, {}
    for slot, view_name in (("front", "sheet_front"),
                            ("left", "sheet_profile")):
        view = by_view.get(view_name)
        if view is None:
            raise ConditioningError(
                f"the reference pack carries no {view_name!r} view")
        rgba = read_png(pack_root / view["outputs"]["rgba"]["path"])
        if rgba.shape[2] != 4:
            raise ConditioningError(
                f"{view_name}: the pack's rgba view decoded with "
                f"{rgba.shape[2]} channels")
        colour = rgba[:, :, :3]
        alpha = rgba[:, :, 3]
        images[slot] = _emit_slot(out_dir, "R1-pack-mv", slot,
                                  colour, alpha)
        slots[slot] = {
            "source_view": view_name,
            "source": "factory.generation.reference.build_pack()",
            "crop": dict(view["crop"]),
            "native_size": [view["crop"]["width"], view["crop"]["height"]],
            "alpha_source": (
                "the pack's own `<view>_rgba.png`: the COMMITTED "
                "AF-RC1G subject mask with interior holes refilled"),
            "alpha_cut": bool(view["alpha_cut"]),
            "alpha_evidence": {
                "pack_view_rgba_sha256":
                    view["outputs"]["rgba"]["sha256"],
                "pack_alpha_coverage": view["alpha_coverage"],
                "mask_sha256": view["alpha_evidence"].get("mask_sha256"),
                "interior_holes_refilled_px": view["alpha_evidence"].get(
                    "interior_holes_refilled_px"),
            },
            "resized": None,
        }
    return {
        "recipe_id": "R1-pack-mv",
        "what": ("the same two slots as the control, but sourced from "
                 "the REAL nine-view reference pack rather than from a "
                 "hand-rolled fallback."),
        "isolates": ("the real pack versus the fallback the runtime lane "
                     "built for itself, at unchanged resolution. The "
                     "only substantive difference the pack introduces is "
                     "that its alpha refills interior holes."),
        "reference_authority": PRIMARY,
        "may_auto_promote": False,
        "source": "factory.generation.reference.build_pack(), rebuilt "
                  "from tracked code and tracked assets in this run",
        "pack": {
            "schema_version": pack["schema_version"],
            "content_digest": pack["content_digest"],
            "content_digest_note": (
                "freshly computed by THIS run. N1's recorded digest is "
                "not asserted here: the pack's digest incorporates an "
                "absolute path and a `lane_a_contracts` field that was "
                "null before Lane A landed."),
            "campaign": pack["campaign"],
            "sheet_sha256": pack["sheet"]["sha256"],
        },
        "canvas": None,
        "resampling_filter": None,
        "margin": None,
        "alpha_cut": True,
        "alpha_cut_reason": "the pack's own alpha, carried through",
        "accessory_matte": None,
        "slots": slots,
        "slots_absent": _slots_absent(slots),
        "images": images,
    }


def _r2_hires(out_dir: Path, opened: dict) -> dict:
    """The first high-resolution MULTI-VIEW conditioning this project
    has produced: the 425x460 head close-up in `front`, the 170x182 left
    profile in `left`, both padded onto one square canvas."""
    return _padded_two_view(out_dir, opened, "R2-hires-mv",
                            matte=False,
                            what=("the 425x460 head close-up in `front` "
                                  "and the 170x182 left profile in "
                                  "`left`, each scaled by ONE factor "
                                  "(no stretch) and padded onto a common "
                                  f"{CANVAS_SIZE}x{CANVAS_SIZE} canvas."),
                            isolates=("resolution AND a genuine "
                                      "multi-view profile. The only "
                                      "high-resolution view ever fed was "
                                      "fed alone; the only multi-view "
                                      "pack ever fed was the "
                                      "low-resolution one."))


def _r3_clean(out_dir: Path, opened: dict) -> dict:
    """`R2-hires-mv` with an accessory matte applied — measured at zero."""
    record = _padded_two_view(
        out_dir, opened, "R3-clean", matte=True,
        what=("`R2-hires-mv` with the committed AF-RC1G occluder "
              "components subtracted from the alpha, the forehead tiara "
              "KEPT."),
        isolates="accessory contamination")
    changed = any(slot["accessory_matte"]["removed_px"]
                  for slot in record["slots"].values())
    record["alpha_cut"] = True
    if not changed:
        record["equivalent_to_recipe"] = "R2-hires-mv"
        record["equivalence_note"] = (
            "MEASURED, not assumed: the committed `occluders` layer and "
            "the committed `subject` layer are DISJOINT in every view, "
            "so the hoops, the lit joint and the smoke plume are already "
            "at alpha 0 before an accessory matte runs. This recipe's "
            "conditioning images are therefore byte-identical to "
            "R2-hires-mv's. A candidate generated from it at the same "
            "seed is an in-batch REPRODUCIBILITY control, not an "
            "independent conditioning row.")
        record["alpha_cut_reason"] = (
            "the committed AF-RC1G subject mask. The requested accessory "
            "matte removed 0 px because there was nothing left to "
            "remove; see accessory_matte for the counts.")
    return record


def _padded_two_view(out_dir: Path, opened: dict, recipe_id: str, *,
                     matte: bool, what: str, isolates: str) -> dict:
    images, slots = {}, {}
    for slot, view in (("front", ViewId.SHEET_CLOSEUP),
                       ("left", ViewId.SHEET_PROFILE)):
        record = frozen_view(opened, view, refill_holes=True)
        matte_report = None
        alpha = record["alpha"]
        if matte:
            result = accessory_matte(record)
            alpha = result["alpha"]
            matte_report = result["measurement"]
        colour, alpha_u8, placement = place_on_canvas(record["rgb"], alpha)
        images[slot] = _emit_slot(out_dir, recipe_id, slot, colour, alpha_u8)
        slots[slot] = _slot_record(record, resized=placement)
        slots[slot]["accessory_matte"] = matte_report
    return {
        "recipe_id": recipe_id,
        "what": what,
        "isolates": isolates,
        "reference_authority": PRIMARY,
        "may_auto_promote": False,
        "source": "the FROZEN AF-RC1G head crops of the PRIMARY sheet",
        "canvas": [CANVAS_SIZE, CANVAS_SIZE],
        "resampling_filter": RESAMPLING_FILTER,
        "margin": SUBJECT_MARGIN,
        "alpha_cut": True,
        "alpha_cut_reason": ("the committed AF-RC1G subject mask, "
                             "interior holes refilled"),
        "accessory_matte": ("applied; see each slot" if matte else None),
        "slots": slots,
        "slots_absent": _slots_absent(slots),
        "images": images,
    }


def _r4_portrait(out_dir: Path, opened: dict) -> dict:
    """The SECONDARY_REFERENCE_EXPERIMENT, derived and fail-closed."""
    entry, path = secondary_entry(opened)
    image = read_png(path)
    rgb = image[:, :, :3].astype(np.float64) / 255.0
    calibration = head_stability_calibration(sheet_rgb_cached(opened))
    cut = portrait_alpha(rgb, calibration)

    accepted = bool(cut["accepted"])
    colour_u8 = image[:, :, :3].astype(np.uint8)
    if accepted:
        colour, alpha_u8, placement = place_on_canvas(
            colour_u8, cut["alpha"])
    else:
        # An unmarked bad cut is worse than a missing one. The recipe is
        # still EMITTED and still goes on the contact sheet -- seeing the
        # refused matte costs no GPU time and is the evidence behind the
        # refusal -- but it carries alpha_cut false and is not generated
        # from.
        alpha_view = (cut["alpha"] if cut["alpha"] is not None
                      else np.ones(colour_u8.shape[:2], dtype=bool))
        colour, alpha_u8, placement = place_on_canvas(
            colour_u8, alpha_view)
    images = {"front": _emit_slot(out_dir, "R4-portrait", "front",
                                  colour, alpha_u8)}
    slots = {
        "front": {
            "source_view": "SECONDARY head portrait",
            "source_sha256": entry["sha256"],
            "source_path": entry["path"],
            "classification": entry["classification"],
            "native_size": [entry["width"], entry["height"]],
            "crop": None,
            "alpha_source": (
                "derived here by AF-RC1G's own head recipe "
                "(generation.reference.derived_head_alpha); AF-RC1G "
                "froze no mask for this image"),
            "alpha_cut": accepted,
            "alpha_evidence": cut["evidence"],
            "resized": placement,
            "accessory_matte": None,
        }
    }
    return {
        "recipe_id": "R4-portrait",
        "what": (f"the {entry['width']}x{entry['height']} SECONDARY head "
                 f"portrait, matted, in the `front` slot."),
        "isolates": ("whether roughly 3x the conditioning resolution "
                     "buys better facial anatomy."),
        "reference_authority": SECONDARY_EXPERIMENT,
        "may_auto_promote": False,
        "authority_note": (
            "SECONDARY / HISTORICAL. Does not change canonical modeling "
            "authority, cannot auto-promote, and must be judged against "
            "the PRIMARY turnaround references rather than against "
            "itself. Recorded here, at build time, where it cannot be "
            "reconstructed later."),
        "source": "the SECONDARY entry of the tracked reference package, "
                  "reached by HASH through the AF-RC1 door",
        "canvas": [CANVAS_SIZE, CANVAS_SIZE],
        "resampling_filter": RESAMPLING_FILTER,
        "margin": SUBJECT_MARGIN,
        "alpha_cut": accepted,
        "alpha_cut_reason": (
            "the derived cut is at least as stable as the least stable "
            "head crop AF-RC1G already accepted"
            if accepted else
            "REFUSED: " + "; ".join(cut["evidence"].get("failures", []))),
        "refused": not accepted,
        "generate": accepted,
        "generate_note": (
            "authorised for exactly one candidate"
            if accepted else
            "NOT generated. The wave authorises exactly one candidate on "
            "this reference; spending it on a matte that fails "
            "AF-RC1G's own stability bar would ship a guess. The "
            "authorisation is preserved, unused."),
        "accessory_matte": None,
        "slots": slots,
        "slots_absent": _slots_absent(slots),
        "images": images,
    }


def _slot_record(record: dict, *, resized) -> dict:
    return {
        "source_view": record["view_id"],
        "source": "factory.rc1g.views (FROZEN), crop inherited verbatim",
        "crop": record["crop"],
        "native_size": [record["crop"]["width"], record["crop"]["height"]],
        "alpha_source": record["alpha_source"],
        "alpha_cut": True,
        "alpha_evidence": record["alpha_evidence"],
        "resized": resized,
    }


#: Why a slot is empty. An absent back view is the difference between a
#: modelled back and an invented one, so it is recorded on the recipe
#: rather than noticed later by whoever is puzzled by the result.
SLOT_ABSENCE_REASONS = {
    "back": ("no back view is supplied; the model infers the back of "
             "the head"),
    "right": ("the turnaround shows the character's LEFT profile only; "
              "the model infers the right side"),
    "left": ("no profile is supplied; the model infers the whole side"),
    "front": ("no frontal view is supplied"),
}


def _slots_absent(slots: dict) -> dict:
    return {slot: SLOT_ABSENCE_REASONS[slot] for slot in SLOTS
            if slot not in slots}


def conditioning_spec(recipe: dict, root) -> dict:
    """`slot -> {"image": path, "mask": None}` for a runtime request.

    Every emitted image is RGBA with a real alpha channel, so no
    separate mask is ever composed at the last moment.
    """
    root = Path(root)
    return {slot: {"image": str(root / image["path"]), "mask": None}
            for slot, image in sorted(recipe["images"].items())}


# ---------------------------------------------------------------------
# The recipe contact sheet
# ---------------------------------------------------------------------

_INK = (18, 18, 22)
_PAPER = (244, 244, 246)
_AMBER = (150, 96, 8)
_PANEL = 300
_PAD = 16
_HEADER = 96
_CAPTION = 108

_GLYPHS = {
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"),
    "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"),
    "7": ("111", "001", "010", "010", "010"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "111"),
    "A": ("010", "101", "111", "101", "101"),
    "B": ("110", "101", "110", "101", "110"),
    "C": ("011", "100", "100", "100", "011"),
    "D": ("110", "101", "101", "101", "110"),
    "E": ("111", "100", "110", "100", "111"),
    "F": ("111", "100", "110", "100", "100"),
    "G": ("011", "100", "101", "101", "011"),
    "H": ("101", "101", "111", "101", "101"),
    "I": ("111", "010", "010", "010", "111"),
    "J": ("001", "001", "001", "101", "010"),
    "K": ("101", "110", "100", "110", "101"),
    "L": ("100", "100", "100", "100", "111"),
    "M": ("101", "111", "111", "101", "101"),
    "N": ("101", "111", "111", "111", "101"),
    "O": ("010", "101", "101", "101", "010"),
    "P": ("110", "101", "110", "100", "100"),
    "Q": ("010", "101", "101", "111", "011"),
    "R": ("110", "101", "110", "110", "101"),
    "S": ("011", "100", "010", "001", "110"),
    "T": ("111", "010", "010", "010", "010"),
    "U": ("101", "101", "101", "101", "111"),
    "V": ("101", "101", "101", "101", "010"),
    "W": ("101", "101", "111", "111", "101"),
    "X": ("101", "101", "010", "101", "101"),
    "Y": ("101", "101", "010", "010", "010"),
    "Z": ("111", "001", "010", "100", "111"),
    "-": ("000", "000", "111", "000", "000"),
    ".": ("000", "000", "000", "000", "010"),
    ",": ("000", "000", "000", "010", "100"),
    ":": ("000", "010", "000", "010", "000"),
    "/": ("001", "001", "010", "100", "100"),
    "(": ("001", "010", "010", "010", "001"),
    ")": ("100", "010", "010", "010", "100"),
    "x": ("000", "101", "010", "101", "000"),
    "%": ("101", "001", "010", "100", "101"),
    "+": ("000", "010", "111", "010", "000"),
    "=": ("000", "111", "000", "111", "000"),
    "!": ("010", "010", "010", "000", "010"),
    " ": ("000", "000", "000", "000", "000"),
}


def _text(canvas: np.ndarray, x: int, y: int, message: str, *,
          scale: int = 2, colour=_INK) -> None:
    """A 3x5 bitmap font. Deliberately tiny and dependency-free.

    A board that needs a font file is a board that cannot be produced
    on a machine that does not have one.
    """
    cursor = x
    for char in str(message):
        glyph = _GLYPHS.get(char) or _GLYPHS.get(char.upper())
        if glyph is None:
            glyph = _GLYPHS[" "]
        for row, bits in enumerate(glyph):
            for col, bit in enumerate(bits):
                if bit != "1":
                    continue
                y0 = y + row * scale
                x0 = cursor + col * scale
                if (0 <= y0 < canvas.shape[0] - scale
                        and 0 <= x0 < canvas.shape[1] - scale):
                    canvas[y0:y0 + scale, x0:x0 + scale] = colour
        cursor += 4 * scale


def _composite(rgba_path: Path, size: int) -> np.ndarray:
    """A recipe image as the model will receive it: composited over its
    own alpha, on the neutral panel colour, at panel scale."""
    image = read_png(rgba_path)
    colour = image[:, :, :3].astype(np.float64) / 255.0
    alpha = (image[:, :, 3].astype(np.float64) / 255.0
             if image.shape[2] == 4
             else np.ones(image.shape[:2], dtype=np.float64))
    height, width = colour.shape[:2]
    scale = size / float(max(height, width))
    out_h = max(1, int(round(height * scale)))
    out_w = max(1, int(round(width * scale)))
    colour = resample(colour, out_h, out_w)
    alpha = resample(alpha, out_h, out_w)[:, :, None]
    backdrop = np.full((out_h, out_w, 3), 0.82, dtype=np.float64)
    blended = colour * alpha + backdrop * (1.0 - alpha)
    panel = np.full((size, size, 3), 0.82, dtype=np.float64)
    y0 = (size - out_h) // 2
    x0 = (size - out_w) // 2
    panel[y0:y0 + out_h, x0:x0 + out_w] = blended
    return np.rint(np.clip(panel, 0.0, 1.0) * 255.0).astype(np.uint8)


def recipe_sheet(document: dict, root, out_path) -> Path:
    """One PNG showing every recipe's conditioning images as the model
    will actually receive them, composited over their alpha, side by
    side and labelled.

    This is how a recipe is audited without reading JSON, and it costs
    no GPU time. Every recipe appears, including refused ones.
    """
    root = Path(root)
    recipes = document["recipes"]
    columns = max(len(recipe["images"]) for recipe in recipes.values())
    rows = len(RECIPE_IDS)
    width = _PAD + columns * (_PANEL + _PAD)
    height = _HEADER + rows * (_PANEL + _CAPTION + _PAD) + _PAD
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :] = _PAPER

    _text(canvas, _PAD, 20, "AFGEN N2 CONDITIONING RECIPES", scale=3)
    _text(canvas, _PAD, 50,
          "what the model is shown, composited over its own alpha. "
          "no hue threshold anywhere.", scale=1)
    _text(canvas, _PAD, 66,
          f"canvas {CANVAS_SIZE}x{CANVAS_SIZE}  margin {SUBJECT_MARGIN}  "
          f"filter {RESAMPLING_FILTER}  |  approves nothing", scale=1)

    y = _HEADER
    for recipe_id in RECIPE_IDS:
        recipe = recipes[recipe_id]
        secondary = recipe["reference_authority"] == SECONDARY_EXPERIMENT
        colour = _AMBER if (secondary or recipe.get("refused")) else _INK
        x = _PAD
        for slot in SLOTS:
            image = recipe["images"].get(slot)
            if image is None:
                continue
            panel = _composite(root / image["path"], _PANEL)
            canvas[y:y + _PANEL, x:x + _PANEL] = panel
            _text(canvas, x + 4, y + _PANEL + 6,
                  f"{slot}  {image['size'][0]}x{image['size'][1]}  "
                  f"cover {image['alpha_coverage']:.3f}", scale=1,
                  colour=_INK)
            _text(canvas, x + 4, y + _PANEL + 20,
                  f"sha {image['sha256'][:16]}", scale=1, colour=_INK)
            x += _PANEL + _PAD
        _text(canvas, _PAD, y + _PANEL + 40, recipe_id, scale=2,
              colour=colour)
        label = recipe["reference_authority"]
        if recipe.get("refused"):
            label += "  --  REFUSED, NOT GENERATED"
        _text(canvas, _PAD, y + _PANEL + 58, label, scale=1, colour=colour)
        _text(canvas, _PAD, y + _PANEL + 72,
              f"may_auto_promote {str(recipe['may_auto_promote']).lower()}"
              f"   digest {recipe['recipe_digest'][:16]}", scale=1,
              colour=_INK)
        _text(canvas, _PAD, y + _PANEL + 86,
              recipe["isolates"][:140], scale=1, colour=_INK)
        y += _PANEL + _CAPTION + _PAD

    out_path = Path(out_path)
    write_png(out_path, canvas)
    return out_path


# ---------------------------------------------------------------------
# The sweep ledger
# ---------------------------------------------------------------------

SWEEP_LEDGER_VERSION = "afgen-n2-sweep-ledger-0.1.0"


def ledger_row(candidate_id: str, recipe: dict, record: dict, *,
               seed: int) -> dict:
    """One sweep row: how a candidate was conditioned, and what came out.

    Provider-neutral by construction — every generator-specific value
    arrives already reduced to a digest or a count. This function names
    no model and reads no setting.

    Anything the record does not carry is `None`, never a plausible
    default: absence of evidence is not success.
    """
    mesh = record.get("mesh") or {}
    return {
        "candidate_id": candidate_id,
        "recipe_id": recipe["recipe_id"],
        "recipe_digest": recipe["recipe_digest"],
        "seed": int(seed),
        "reference_authority": recipe["reference_authority"],
        "may_auto_promote": recipe["may_auto_promote"],
        "conditioning_slots": sorted(recipe["images"]),
        "conditioning_image_sha256": {
            slot: image["sha256"]
            for slot, image in sorted(recipe["images"].items())},
        "generator_params_digest": record.get("generator_params_digest"),
        "ok": bool(record.get("ok")),
        "error": record.get("error"),
        "mesh_sha256": record.get("mesh_sha256"),
        "mesh_bytes": record.get("mesh_bytes"),
        "vertices": mesh.get("vertices"),
        "faces": mesh.get("faces"),
        "components": mesh.get("components"),
        "is_watertight": mesh.get("is_watertight"),
        "extents": mesh.get("extents"),
        "generate_seconds": record.get("generate_seconds"),
        "peak_vram_bytes": record.get("peak_vram_bytes"),
        "gpu_lease_taken": record.get("gpu_lease_taken"),
        "usable_as_training_data": record.get("usable_as_training_data"),
        "commercial_use_cleared": record.get("commercial_use_cleared"),
        "deterministic": False,
        "deterministic_note": (
            "Neural output is NOT deterministic and is never described "
            "as such. This row is pinned by mesh_sha256 + seed + weights "
            "digests + generator_params_digest."),
    }


def write_sweep_ledger(path, rows, *, held_fixed: dict,
                       recipes: dict, notes: dict) -> dict:
    """The ledger the Lead attributes every visible difference from.

    `held_fixed` is the generator parameter set that did NOT move, which
    is the only reason a difference between two rows can be attributed
    to conditioning at all.
    """
    document = {
        "schema_version": SWEEP_LEDGER_VERSION,
        "held_fixed": dict(held_fixed),
        "held_fixed_note": (
            "Generator parameters are HELD FIXED across the whole "
            "sweep. This is a controlled test of CONDITIONING; moving "
            "the mesher or the octree at the same time would confound "
            "every comparison on the board."),
        "one_variable_per_row": True,
        "no_hidden_aggregate": (
            "There is no blended similarity score, no ranking and no "
            "PASS in this ledger. Any ranking must go through a "
            "weighting the caller names and owns."),
        "originality": (
            "A higher similarity score NEVER overrides an originality "
            "constraint. Nothing here promotes anything, approves a "
            "head, or clears a character."),
        "recipes": {
            recipe_id: {
                "recipe_digest": recipe["recipe_digest"],
                "reference_authority": recipe["reference_authority"],
                "may_auto_promote": recipe["may_auto_promote"],
                "isolates": recipe["isolates"],
                "alpha_cut": recipe["alpha_cut"],
                "refused": recipe.get("refused", False),
                "equivalent_to_recipe": recipe.get("equivalent_to_recipe"),
            }
            for recipe_id, recipe in sorted(recipes.items())},
        "notes": dict(notes),
        "rows": list(rows),
    }
    path = Path(path)
    path.write_bytes(
        (json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False)
         + "\n").encode("utf-8"))
    return document


def alpha_iou(left: np.ndarray, right: np.ndarray) -> float:
    """Intersection over union of two alpha masks. Re-exported so a
    caller comparing two recipes uses the frozen implementation."""
    return float(iou(np.asarray(left, dtype=bool),
                     np.asarray(right, dtype=bool)))
