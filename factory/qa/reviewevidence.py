"""Review evidence is BYTES that were opened, not names that were written.

THE DEFECT THIS EXISTS FOR, confirmed 2026-09-24. The wrist review
packet answered `matched_close_camera_target_comparison_is_present`
from METADATA. Any composed sheet whose FILE NAME contained "target"
produced a comparison carrying the bound digest (copied from a module
constant), three identical camera labels (written by the packet
itself), and a view name. No image was opened. A target filename that
did not exist passed.

So every claim a review gate accepts is re-derived here from the files:

  * the TARGET image is opened, decoded, checked for real dimensions and
    non-flat content, and sha256-hashed from the same bytes that were
    decoded. The digest must equal rank 1 of the bound reference
    hierarchy, read from `contracts/reference/lord-z-final-target.json`
    -- never from the claim, and never from a constant in the caller.
  * the CANDIDATE close-up is opened, decoded and hashed the same way,
    and must appear in its render RECEIPT with that exact digest. The
    receipt must name the candidate .blend by sha256, and that must
    equal the sha256 of the candidate .blend under review, which is
    itself opened and hashed.
  * the candidate close-up must actually be a CLOSE-UP of the named
    region: the region's centre and radius come from the bound
    reference-derived contract, and the receipt's own perspective
    camera must put it in frame across a meaningful share of it
    (`factory.visualqa.rendercoverage.closeup_region_coverage`), with
    rendered subject inside the projected disc.

THE TARGET HAS NO CAMERA. It is one GENERATED image. A claim that gives
it a camera id -- equal to the candidate's or not -- is fabricated by
construction and is refused. The target's presentation is declared as
`REFERENCE_ONLY_APPEARANCE_AUTHORITY`: it is shown beside the candidate
for APPEARANCE, it proves nothing about framing, scale or construction,
and candidate region coverage is proven separately, from the candidate's
own receipt.

THE RENDER RECEIPT CONTRACT (`RECEIPT_CONTRACT`). Two shapes are read:

  generic   {"candidate": {"sha256"}, "images": {<png name>: ROW}}
  wrist     {"ledger": {"candidate": {"sha256"},
                        "boards": {"rows": {<png name>: ROW}}}}

  ROW       {"sha256": <png bytes>, "camera": CAMERA}   (or ROW is CAMERA
            itself with "sha256" beside it, as the wrist stage nests it)
  CAMERA    {"projection": "PERSP", "lens_mm", "sensor_width_mm",
             "sensor_fit": "AUTO", "location", "rotation_euler",
             "direction", "resolution"}

The wrist-corrected stage as of 04525dd5 records the candidate sha256
but NOT a per-image sha256 and NOT `lens_mm` (its camera block writes the
lens under `ortho_scale`). Its receipts are therefore REFUSED here, by
name, until the stage records them. That is the intended outcome: a
receipt that cannot say which bytes it rendered cannot bind them.

WHAT THIS CANNOT SEE: whether the candidate LOOKS like the target. That
is Gary's. Nothing here approves an appearance.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np

from factory.visualqa import rendercoverage as RC

REPO_ROOT = Path(__file__).resolve().parents[2]

REFERENCE_CONTRACT = (REPO_ROOT / "contracts" / "reference"
                      / "lord-z-final-target.json")
GEOMETRY_CONTRACT = (REPO_ROOT / "contracts" / "components" / "lord-z"
                     / "pre-authoring-geometry.json")

SCHEMA = "af-review-evidence/1"

#: How the final target is presented. The ONLY accepted value.
TARGET_PRESENTATION = "REFERENCE_ONLY_APPEARANCE_AUTHORITY"

#: Keys that would give the generated target a camera. Any of them in a
#: claim is a refusal, whatever its value.
TARGET_CAMERA_KEYS = ("target_camera_id", "target_camera", "camera_id")

#: Old-schema labels that are ignored (reported, never read as proof).
IGNORED_LABELS = ("candidate_camera_id", "candidate_view", "target_view",
                  "target_sha256")

#: The fields a comparison claim must carry, each a thing to OPEN.
REQUIRED_COMPARISON = ("target_image", "target_presentation",
                       "candidate_blend", "candidate_image",
                       "candidate_receipt", "region")

#: The fields a close-up verdict's evidence must carry.
REQUIRED_CLOSEUP = ("candidate_blend", "candidate_image",
                    "candidate_receipt")

#: At least this share of the projected region disc must be subject.
REGION_MIN_SUBJECT_FRACTION = 0.25

#: A target with less luminance span than this is a flat image.
TARGET_MIN_LUMINANCE_SPAN = 25.0

RECEIPT_CONTRACT = {
    "candidate_sha256": ("candidate.sha256", "ledger.candidate.sha256"),
    "image_rows": ("images.<png name>", "ledger.boards.rows.<png name>"),
    "row": ("sha256", "camera"),
    "camera": ("projection", "lens_mm", "sensor_width_mm", "sensor_fit",
               "location", "rotation_euler", "direction", "resolution"),
}

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class EvidenceError(ValueError):
    """A bound authority this module needs is itself unreadable."""


# --------------------------------------------------------------------
# authorities
# --------------------------------------------------------------------

def bound_target(contract=REFERENCE_CONTRACT):
    """Rank 1 of the reference hierarchy: {"sha256", "path"}."""
    doc = json.loads(Path(contract).read_text(encoding="utf-8"))
    ranked = [row for row in doc.get("hierarchy", [])
              if row.get("rank") == 1]
    if len(ranked) != 1 or not _HEX64.match(str(ranked[0].get("sha256"))):
        raise EvidenceError("%s has no single rank-1 target with a sha256"
                            % contract)
    return {"sha256": ranked[0]["sha256"], "path": ranked[0].get("path"),
            "contract": str(contract)}


def bound_region(name, contract=GEOMETRY_CONTRACT):
    """(centre_m in the CANDIDATE frame, radius_m, provenance) for a
    named region, from the reference-derived interface contract.

    Only the two wrists are bound. Any other name is None: an unbound
    region cannot be covered, and inventing one from the camera would
    prove only that the camera looks where it looks.
    """
    match = re.match(r"^wrist-(Left|Right)$", str(name))
    if not match:
        return None
    doc = json.loads(Path(contract).read_text(encoding="utf-8"))
    key = "wrist-%s" % match.group(1).lower()
    loop = doc["interfaces"][key]["loop"]
    offset = doc["interfaces"]["frame"]["candidate_to_master_offset_m"]
    centre = [float(c) + float(o) for c, o in zip(loop["centroid_m"],
                                                  offset)]
    return centre, float(loop["radius_max_m"]), {
        "contract": str(contract), "interface": key,
        "centre": "loop.centroid_m + frame.candidate_to_master_offset_m",
        "radius": "loop.radius_max_m",
        "shape_source": loop.get("shape_source"),
    }


# --------------------------------------------------------------------
# opening things
# --------------------------------------------------------------------

def hash_file(path):
    """(sha256, size) from the bytes, or (None, None) if unreadable."""
    try:
        data = Path(path).read_bytes()
    except (OSError, TypeError, ValueError):
        return None, None
    return hashlib.sha256(data).hexdigest(), len(data)


def open_image(path):
    """(record, refusals, array). The digest and the pixels come from ONE
    read of the file, so the hashed bytes are the decoded bytes."""
    record = {"path": str(path), "exists": False}
    try:
        p = Path(path)
    except TypeError:
        return record, ["image path %r is not a path" % (path,)], None
    if not p.is_file():
        return record, ["image %s does not exist" % p], None
    record["exists"] = True
    data = p.read_bytes()
    record["sha256"] = hashlib.sha256(data).hexdigest()
    record["bytes"] = len(data)
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            if img.mode not in ("RGB", "RGBA", "L", "LA"):
                img = img.convert("RGBA")
            array = np.asarray(img).copy()
            record["format"] = img.format
            record["mode"] = img.mode
    except Exception as exc:              # any decode failure refuses
        return record, ["image %s does not decode: %s" % (p, exc)], None
    if array.ndim == 2:
        array = array[:, :, None]
    height, width = int(array.shape[0]), int(array.shape[1])
    record["width"], record["height"] = width, height
    if width < 16 or height < 16:
        return record, ["image %s is %dx%d, not a board"
                        % (p, width, height)], None
    measured = RC.measure_emptiness_array(array)
    record["frame_luminance_span"] = round(
        measured["frame_luminance_span"], 3)
    record["subject_fraction"] = round(measured["subject_fraction"], 5)
    return record, [], array


def _get_path(doc, dotted):
    node = doc
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


# --------------------------------------------------------------------
# the target
# --------------------------------------------------------------------

def verify_target(path, *, bound=None):
    """(record, refusals) for the final-target image."""
    bound = bound or bound_target()
    record, refusals, array = open_image(path)
    record["bound_sha256"] = bound["sha256"]
    record["presentation"] = TARGET_PRESENTATION
    if refusals:
        return record, refusals
    if record["sha256"] != bound["sha256"]:
        refusals.append(
            "target %s hashes to %s, not the bound rank-1 target %s: changed "
            "bytes are a different image" % (path, record["sha256"],
                                             bound["sha256"]))
    if record["frame_luminance_span"] < TARGET_MIN_LUMINANCE_SPAN:
        refusals.append("target %s is one flat colour (span %.2f)"
                        % (path, record["frame_luminance_span"]))
    return record, refusals


# --------------------------------------------------------------------
# the candidate close-up
# --------------------------------------------------------------------

def receipt_binding(receipt, image_name):
    """(candidate_sha256, image_sha256, camera, refusals) from a receipt,
    for one image, under `RECEIPT_CONTRACT`."""
    refusals = []
    if not isinstance(receipt, dict):
        return None, None, None, ["the receipt is not a JSON object"]
    candidate = (_get_path(receipt, "candidate.sha256")
                 or _get_path(receipt, "ledger.candidate.sha256"))
    if not _HEX64.match(str(candidate or "")):
        refusals.append(
            "the receipt names no candidate .blend sha256 (candidate.sha256 "
            "or ledger.candidate.sha256); a render that cannot say what it "
            "rendered binds to nothing")
        candidate = None
    rows = receipt.get("images")
    if not isinstance(rows, dict):
        rows = _get_path(receipt, "ledger.boards.rows")
    row = rows.get(image_name) if isinstance(rows, dict) else None
    if not isinstance(row, dict):
        refusals.append("the receipt does not list image %r" % image_name)
        return candidate, None, None, refusals
    image_sha = row.get("sha256")
    if not _HEX64.match(str(image_sha or "")):
        refusals.append(
            "the receipt row for %r records no sha256 of the image bytes; "
            "a file name is not a render" % image_name)
        image_sha = None
    camera = row.get("camera") if isinstance(row.get("camera"), dict) \
        else row
    return candidate, image_sha, camera, refusals


def verify_closeup(evidence, region):
    """(record, refusals) for "this image is a close-up of `region` on
    the candidate under review, rendered by the receipt that says so"."""
    record = {"region": region}
    if not isinstance(evidence, dict):
        return record, ["close-up evidence is not an object"]
    missing = [k for k in REQUIRED_CLOSEUP if not evidence.get(k)]
    if missing:
        record["missing"] = missing
        return record, ["close-up evidence is missing %s" % missing]
    refusals = []

    blend_sha, blend_bytes = hash_file(evidence["candidate_blend"])
    record["candidate_blend"] = {"path": str(evidence["candidate_blend"]),
                                 "sha256": blend_sha, "bytes": blend_bytes}
    if blend_sha is None:
        refusals.append("candidate .blend %s cannot be opened"
                        % evidence["candidate_blend"])
    declared = evidence.get("candidate_sha256")
    if declared and blend_sha and declared != blend_sha:
        refusals.append("the claim declares candidate %s but the .blend "
                        "under review hashes to %s" % (declared, blend_sha))

    image_rec, image_refusals, array = open_image(evidence["candidate_image"])
    record["candidate_image"] = image_rec
    refusals.extend(image_refusals)
    if array is not None:
        refusals.extend(RC.emptiness_refusals_of(
            RC.measure_emptiness_array(array)))

    receipt_path = Path(str(evidence["candidate_receipt"]))
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        record["receipt"] = {"path": str(receipt_path),
                             "sha256": hash_file(receipt_path)[0]}
    except (OSError, ValueError) as exc:
        refusals.append("render receipt %s cannot be read: %s"
                        % (receipt_path, exc))
        return record, refusals
    name = Path(str(evidence["candidate_image"])).name
    receipt_candidate, receipt_image, camera, bind_refusals = \
        receipt_binding(receipt, name)
    refusals.extend(bind_refusals)
    record["receipt"]["candidate_sha256"] = receipt_candidate
    record["receipt"]["image_sha256"] = receipt_image
    if receipt_candidate and blend_sha and receipt_candidate != blend_sha:
        refusals.append(
            "the render receipt binds %s to candidate %s, but the candidate "
            "under review is %s: this is a render of a DIFFERENT candidate"
            % (name, receipt_candidate, blend_sha))
    if receipt_image and image_rec.get("sha256") \
            and receipt_image != image_rec["sha256"]:
        refusals.append(
            "the image %s hashes to %s but its receipt recorded %s: these "
            "are not the bytes the receipt rendered"
            % (name, image_rec["sha256"], receipt_image))

    bound = bound_region(region)
    if bound is None:
        refusals.append(
            "region %r has no bound centre and radius in %s; an unbound "
            "region cannot be shown to be covered"
            % (region, GEOMETRY_CONTRACT.name))
        return record, refusals
    centre, radius, provenance = bound
    record["region_source"] = provenance
    if camera is None:
        return record, refusals
    coverage_refusals, coverage = RC.closeup_region_coverage(
        camera, centre, radius)
    record["coverage"] = coverage
    refusals.extend(coverage_refusals)
    if coverage is not None and array is not None:
        if [image_rec["width"], image_rec["height"]] != coverage["resolution"]:
            refusals.append(
                "the receipt camera renders %s but the image is %dx%d; this "
                "camera did not produce these pixels"
                % (coverage["resolution"], image_rec["width"],
                   image_rec["height"]))
        elif not coverage_refusals:
            share = RC.region_subject_fraction(
                array, coverage["centre_px"], coverage["radius_px"])
            coverage["region_subject_fraction"] = (
                None if share is None else round(share, 4))
            if share is None or share < REGION_MIN_SUBJECT_FRACTION:
                refusals.append(
                    "only %s of the projected %s disc is rendered subject "
                    "(floor %.2f): the camera frames the region and the "
                    "image does not show it"
                    % (share, region, REGION_MIN_SUBJECT_FRACTION))
    return record, refusals


# --------------------------------------------------------------------
# the comparison claim
# --------------------------------------------------------------------

def verify_comparison(claim):
    """(ok, measured) for one target-comparison claim. `ok` is True only
    when every file was opened, hashed and bound, and nothing refused."""
    if not isinstance(claim, dict):
        return False, {"missing": list(REQUIRED_COMPARISON),
                       "refusals": ["the comparison is not an object"]}
    missing = [k for k in REQUIRED_COMPARISON if not claim.get(k)]
    refusals = []
    measured = {"schema": SCHEMA, "missing": missing,
                "labels_ignored": sorted(k for k in IGNORED_LABELS
                                         if k in claim)}
    fabricated = sorted(k for k in TARGET_CAMERA_KEYS if k in claim)
    if fabricated:
        refusals.append(
            "the claim gives the final target a camera (%s). The target is "
            "ONE GENERATED IMAGE with no camera; camera equality with it is "
            "fabricated by construction" % ", ".join(fabricated))
    if claim.get("target_presentation") and \
            claim["target_presentation"] != TARGET_PRESENTATION:
        refusals.append("target_presentation %r is not %r"
                        % (claim["target_presentation"],
                           TARGET_PRESENTATION))
    if claim.get("target_image"):
        target, target_refusals = verify_target(claim["target_image"])
        measured["target"] = target
        refusals.extend(target_refusals)
    if claim.get("region") and all(claim.get(k) for k in REQUIRED_CLOSEUP):
        candidate, closeup_refusals = verify_closeup(claim, claim["region"])
        measured["candidate"] = candidate
        refusals.extend(closeup_refusals)
    measured["refusals"] = refusals
    return (not missing and not refusals), measured
