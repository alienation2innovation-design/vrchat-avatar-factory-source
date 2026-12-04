"""AF-RC1G independent QA audit — is the reference grounding trustworthy?

`tools/af/qa_rc1.py` audits the AF-RC1 measuring instrument, whose
targets are all WORLD space against authored bands. AF-RC1G claims
something stronger: that it measures the PRIMARY concept sheet's own
pixels. That claim is only worth as much as its weakest binding, so
this audit asks whether the chain

    sheet bytes -> annotations -> silhouettes -> cameras -> targets

holds end to end, and whether anything in it could be quietly wrong
while still reporting a small number.

WHAT IT VERIFIES

  reference   the sheet still hashes to a3fe17f0..., and every lane's
              committed artefact is bound to those exact bytes
  annotation  the committed landmarks re-derive from pixels in a fresh
              interpreter, and every record is complete and in
              vocabulary
  mirror      the character's left really is on the viewer's right --
              re-derived from PIXELS, not from the landmark lane's own
              test, because a global mirror error still "improves" a
              symmetric metric and so would not announce itself
  silhouette  re-extraction reproduces the committed masks byte for
              byte, the layers are disjoint, the gold hoops are out of
              `subject` and the smoke plume is not in it
  camera      a repeated fit is bit-identical, a digest excludes
              itself, and a restricted view is genuinely absent from
              the gate rather than merely labelled
  targets     gate criterion 7 against the real artefact: every
              gate-eligible target is REFERENCE_PIXEL, no WORLD_M and
              no three-quarter value is gate-eligible, every UNKNOWN
              names its blocker, and an anatomy prior is never
              overwritten by a pixel
  metrics     identical inputs digest identically, a single-region
              perturbation is attributed to that region, and the ears
              are not the default culprit
  parameters  the geometry hash, the anatomy report digest and the
              84 self-checks are all where the split left them
  ledger      an iteration cannot be overwritten, tampering is
              detected, and nothing recorded a human approval
  canonical   nothing canonical moved across the campaign
  ownership   every AF-RC1G branch touched only its declared paths
  findings    the HIGH defect carried out of Wave B2 is re-checked,
              and AF-RC1G is confirmed not to route through it

STANCE

QA MAY NOT REPAIR SOURCE. A failure is reported, never fixed here, and
a check that could not be completed is recorded as `incomplete` and
counts as a FAILURE -- absence of evidence is not success.

Nothing here is an aesthetic judgement. A PASS says the instrument is
sound, not that any head looks good. `feline-head-2.0.0` is an
unapproved WIP and Gary is the visual gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import deque
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _path in (str(REPO_ROOT), str(REPO_ROOT / "blender_scripts"),
              str(REPO_ROOT / "tools" / "af")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from factory.gitenv import git_env  # noqa: E402

QA_RC1G_VERSION = "af-rc1g-qa-0.1.0"

DEFAULT_OUT = (REPO_ROOT / "builds" / "_agents"
               / "qa-rc1g-reference-grounding")

#: The post-B2 freeze this campaign is judged against.
DEFAULT_BASE_SHA = "8237efa1238e67f5ef0c9be3a95759e06c710919"

#: The only authorised modelling reference.
SHEET_SHA256 = ("a3fe17f08a18e0435b25213ff3daea7a81093d00"
                "acb8f43e66d8055406add27d")
SHEET_SIZE = (1448, 1086)

#: EXCLUDED_FROM_DESIGN_TARGET. May never be a positive target on any
#: code path, so its bytes must not appear in any AF-RC1G artefact.
EXCLUDED_SHA256 = ("9eac8bfff422355f8a9bb8c599680ac5e9b60a18"
                   "632679d4142985cf732cdf2c")

#: Beeruz geometry must not have moved. AF-RC1G measures; it corrects
#: nothing.
GEOMETRY_HASH = ("0023f660397dcf29b2cdb52a0cef26b0"
                 "0c43d91bc6eb4cc0ce64a645fe2f42a0")

#: Measured on the pre-split anatomy module. Plain canonical-JSON
#: SHA-256, NOT `rc1.contracts.digest` -- the region-parameters lane
#: pinned it with the former and the two do not agree.
ANATOMY_REPORT_DIGEST = ("23a79510710262edafb48bcfecd4cb54"
                         "17252d66e41050a29b219e7341e85068")
ANATOMY_CHECK_COUNT = 84

#: Paths AF-RC1G must never have touched.
CANONICAL_WITNESSES = (
    "blender_scripts/builder/v2/data/production_base/provenance.json",
    "blender_scripts/builder/v2/data/production_base/base_body.json",
    "blender_scripts/builder/v2/promotion.py",
    "blender_scripts/authoring/promote_base.py",
    "config/factory.toml",
    "assets/REGISTRY.json",
    "assets/reference/lord-beeruz/MANIFEST.json",
)

#: Every AF-RC1G lane with a manifest on disk, including the two Wave
#: C lanes and the decoupling lane that `rc1g_lanes.LANES` omits.
AF_RC1G_TASKS = (
    "rc1g-reference-landmarks",
    "rc1g-reference-silhouettes",
    "rc1g-region-parameters",
    "rc1g-reference-comparator",
    "rc1g-originality-audit",
    "rc1g-camera-calibration",
    "rc1g-camera-decoupling",
    "rc1g-pixel-targets",
    "rc1g-render-review",
    "qa-rc1g-reference-grounding",
)

#: The committed data files whose provenance must name the sheet.
BOUND_ARTEFACTS = ("reference_landmarks", "pose_cameras",
                   "reference_cameras", "pixel_targets")

#: Saturated painted gold. Deliberately a CONCENTRATION probe, not a
#: per-pixel classifier: warm rim light on purple skin also passes it,
#: so the check below asks whether gold is far denser outside
#: `subject` than inside, which a leaked hoop would collapse.
GOLD_MIN_RED = 0.62
GOLD_MIN_RED_MINUS_BLUE = 0.42
MIN_GOLD_CONCENTRATION_RATIO = 2.5

#: Green is the reference's own trap: eyes, gems, pendant and smoke
#: are all saturated green and are NOT separable by hue. Used here
#: only to find CONNECTED COMPONENTS, which position then tells apart.
GREEN_MARGIN = 0.04
GREEN_MIN = 0.25
MIN_PLUME_PIXELS = 1000


#: What a failing check tells you. MEASUREMENT means the instrument
#: itself is unsound and no correction may be driven from it.
#: DOCUMENTATION means a human-readable statement is wrong while every
#: executable path is correct -- still a real defect and still a
#: failure, but it misleads a future reader rather than a metric. The
#: distinction is recorded so the Lead can weigh a docstring against a
#: broken binding instead of seeing one undifferentiated FAIL.
MEASUREMENT = "MEASUREMENT"
DOCUMENTATION = "DOCUMENTATION"


class Audit:
    def __init__(self):
        self.checks: list[dict] = []

    def check(self, name: str, ok, detail=None, note: str = "",
              kind: str = MEASUREMENT):
        self.checks.append({"name": name, "ok": bool(ok), "kind": kind,
                            "detail": detail, "note": note})
        return bool(ok)

    def incomplete(self, name: str, why: str):
        """A check that could not be run is NOT a pass."""
        self.checks.append({"name": name, "ok": False,
                            "kind": MEASUREMENT, "incomplete": True,
                            "note": why})
        return False

    @property
    def failed(self):
        return [c for c in self.checks if not c["ok"]]

    @property
    def incompletes(self):
        return [c for c in self.checks if c.get("incomplete")]

    @property
    def measurement_failures(self):
        return [c for c in self.checks
                if not c["ok"] and c.get("kind") == MEASUREMENT]


# ---------------------------------------------------------------------
# Independent primitives
#
# Reimplemented here rather than imported from the lanes: an audit that
# calls the lane's own helper to check the lane is not a second
# opinion.
# ---------------------------------------------------------------------


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT,
                          capture_output=True, text=True,
                          env=git_env(),
                          check=True).stdout.strip()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _plain_digest(payload) -> str:
    """Canonical-JSON SHA-256, the form the anatomy pins were taken in."""
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")).hexdigest()


def _subprocess_out(script: str) -> str:
    """Run a producer in a FRESH interpreter and return its stdout.

    A second call inside this process could share memoised state --
    every AF-RC1G module caches the decoded sheet -- so only a separate
    process is an independent determinism witness.
    """
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=REPO_ROOT,
        capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip()[-2000:])
    return result.stdout.strip()


_PRELUDE = "import sys; sys.path.insert(0,'blender_scripts');"


def _twice(script: str) -> tuple:
    return _subprocess_out(script), _subprocess_out(script)


def _components(mask) -> list:
    """4-connected components of a boolean array, largest first.

    Written here rather than borrowed from `landmarks._label` so the
    green-blob reasoning is genuinely this lane's own.
    """
    import numpy as np

    mask = np.asarray(mask, dtype=bool)
    height, width = mask.shape
    seen = np.zeros(mask.shape, dtype=bool)
    found = []
    for y0 in range(height):
        for x0 in range(width):
            if not mask[y0, x0] or seen[y0, x0]:
                continue
            queue = deque([(y0, x0)])
            seen[y0, x0] = True
            pixels = []
            while queue:
                y, x = queue.popleft()
                pixels.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < height and 0 <= nx < width \
                            and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        queue.append((ny, nx))
            found.append(pixels)
    found.sort(key=len, reverse=True)
    return found


def _gold(rgb):
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return ((red > GOLD_MIN_RED)
            & (red - blue > GOLD_MIN_RED_MINUS_BLUE)
            & (green > blue) & (red > green))


def _green(rgb):
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return ((green > red + GREEN_MARGIN)
            & (green > blue + GREEN_MARGIN) & (green > GREEN_MIN))


def _data(name: str) -> dict:
    path = REPO_ROOT / "factory" / "rc1g" / "data" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


# =====================================================================
# 1. Reference hash binding
# =====================================================================


def audit_reference_binding(audit: Audit) -> dict:
    """A campaign that started against one image and finished against
    another has measured nothing."""
    from factory.rc1.pngio import read_png_info
    from factory.rc1g import views as V

    path = V.sheet_path()
    if not path.exists():
        audit.incomplete("reference/sheet_present", f"missing at {path}")
        return {}

    actual = _sha256_file(path)
    audit.check("reference/sheet_is_the_authorised_primary",
                actual == SHEET_SHA256,
                detail={"expected": SHEET_SHA256, "actual": actual},
                note="hashed here directly, not via the lane's helper")

    info = read_png_info(path)
    audit.check("reference/sheet_size",
                (info["width"], info["height"]) == SHEET_SIZE,
                detail=[info["width"], info["height"]])

    try:
        reported = V.verify_sheet()
        audit.check("reference/verify_sheet_agrees",
                    reported["sha256"] == actual, detail=reported)
    except Exception as error:                       # noqa: BLE001
        audit.check("reference/verify_sheet_agrees", False,
                    note=f"{type(error).__name__}: {error}")

    # every committed artefact names those exact bytes
    for name in BOUND_ARTEFACTS:
        try:
            sheet = _data(name).get("sheet") or {}
        except Exception as error:                   # noqa: BLE001
            audit.incomplete(f"reference/{name}_bound", str(error))
            continue
        audit.check(f"reference/{name}_bound_to_sheet",
                    sheet.get("sha256") == actual,
                    detail=sheet.get("sha256"))

    from factory.rc1g.contracts import VIEW_ORDER
    for view in VIEW_ORDER:
        sidecar = (REPO_ROOT / "factory" / "rc1g" / "data"
                   / "reference_masks" / f"{view.value}_masks.json")
        if not sidecar.exists():
            audit.incomplete(f"reference/masks_{view.value}_bound",
                             f"no sidecar at {sidecar}")
            continue
        block = json.loads(sidecar.read_text(encoding="utf-8"))
        stated = (block.get("provenance") or {}).get("sheet") or {}
        audit.check(f"reference/masks_{view.value}_bound_to_sheet",
                    stated.get("sha256") == actual,
                    detail=stated.get("sha256"))

    # the excluded graffiti image must not appear anywhere in AF-RC1G
    leaked = []
    for path_ in (REPO_ROOT / "factory" / "rc1g").rglob("*"):
        if not path_.is_file() or path_.suffix not in (".json", ".py"):
            continue
        try:
            text = path_.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if EXCLUDED_SHA256[:16] in text:
            leaked.append(str(path_.relative_to(REPO_ROOT)))
    audit.check("reference/excluded_image_never_referenced",
                not leaked, detail=leaked,
                note="EXCLUDED_FROM_DESIGN_TARGET may never be a "
                     "positive target on any code path")
    return {"sha256": actual, "size": [info["width"], info["height"]]}


# =====================================================================
# 2. Annotation determinism and completeness
# =====================================================================


def audit_annotations(audit: Audit) -> dict | None:
    from factory.rc1g import landmarks as L
    from factory.rc1g import views as V
    from factory.rc1g.contracts import (LANDMARK_SCHEMA_VERSION,
                                        LANDMARKS, POSITIONABLE,
                                        VIEW_ORDER, Confidence,
                                        Visibility)

    try:
        data = L.load_landmarks()
    except Exception as error:                       # noqa: BLE001
        audit.incomplete("annotation/loads",
                         f"{type(error).__name__}: {error}")
        return None

    # the stored digest, recomputed here
    audit.check("annotation/stored_digest_matches_content",
                L.landmarks_digest(data) == data.get("digest"),
                detail=data.get("digest"))
    audit.check("annotation/schema_version",
                data.get("schema_version") == LANDMARK_SCHEMA_VERSION,
                detail=data.get("schema_version"))

    # loading twice in FRESH interpreters gives the same digest
    script = (_PRELUDE + "from factory.rc1g import landmarks as L;"
              "print(L.load_landmarks()['digest'])")
    try:
        first, second = _twice(script)
        audit.check("annotation/load_digest_stable_across_processes",
                    first == second == data["digest"],
                    detail={"first": first, "second": second})
    except RuntimeError as error:
        audit.incomplete("annotation/load_digest_stable_across_"
                         "processes", str(error))

    # and REBUILDING from the sheet's pixels reproduces it -- the
    # strong form: the file is not merely self-consistent, it is what
    # the extractor reads off the reference today
    script = (_PRELUDE + "from factory.rc1g import landmarks as L;"
              "print(L.landmarks_digest(L.build_landmarks()))")
    try:
        first, second = _twice(script)
        audit.check("annotation/rebuild_from_pixels_reproduces_digest",
                    first == second == data["digest"],
                    detail={"first": first, "second": second,
                            "committed": data["digest"]})
    except RuntimeError as error:
        audit.incomplete("annotation/rebuild_from_pixels_reproduces_"
                         "digest", str(error))

    # every record complete, in vocabulary, in frame -- read off the
    # RAW json rather than through `load_landmarks`, which revalidates
    # and would hide a defect by raising before we could count it
    raw = json.loads(
        (REPO_ROOT / "factory" / "rc1g" / "data"
         / "reference_landmarks.json").read_text(encoding="utf-8"))
    incomplete_records, out_of_vocab, out_of_frame = [], [], []
    visibility_violations, total = [], 0
    for view_name, block in (raw.get("views") or {}).items():
        for key, record in (block.get("landmarks") or {}).items():
            total += 1
            where = f"{view_name}/{key}"
            for field in ("id", "view", "region", "side", "visibility",
                          "confidence", "method", "derived_by"):
                if not record.get(field):
                    incomplete_records.append(f"{where}:{field}")
            if key not in LANDMARKS:
                out_of_vocab.append(where)
            u, v = record.get("u"), record.get("v")
            if u is not None:
                if not (0.0 <= float(u) <= 1.0
                        and 0.0 <= float(v) <= 1.0):
                    out_of_frame.append(where)
            positioned = u is not None and v is not None
            try:
                vis = Visibility(record["visibility"])
                conf = Confidence(record["confidence"])
            except Exception:                        # noqa: BLE001
                visibility_violations.append(f"{where}:bad-enum")
                continue
            should = (vis in POSITIONABLE
                      and conf is not Confidence.UNKNOWN)
            if should != positioned:
                visibility_violations.append(
                    f"{where}:{vis.value}/{conf.value}"
                    f"{' has' if positioned else ' lacks'} a coordinate")

    audit.check("annotation/every_record_is_complete",
                not incomplete_records, detail=incomplete_records[:20])
    audit.check("annotation/vocabulary_is_closed",
                not out_of_vocab, detail=out_of_vocab[:20])
    audit.check("annotation/coordinates_lie_in_the_unit_square",
                not out_of_frame, detail=out_of_frame[:20])
    audit.check("annotation/absence_of_evidence_carries_no_position",
                not visibility_violations,
                detail=visibility_violations[:20],
                note="an occluded point with a coordinate, or a "
                     "visible one without, would let 'I cannot see "
                     "it' become 'it is not there'")

    # the crops are the frozen registry's, not the file's own
    crop_drift = []
    for view in VIEW_ORDER:
        stored = (raw.get("views") or {}).get(view.value, {}).get("crop")
        if stored != V.view_crop(view):
            crop_drift.append(view.value)
    audit.check("annotation/crops_match_the_frozen_registry",
                not crop_drift, detail=crop_drift,
                note="every coordinate is crop-relative, so a drifted "
                     "crop silently moves every point")
    audit.check("annotation/all_four_views_present",
                sorted((raw.get("views") or {})) ==
                sorted(v.value for v in VIEW_ORDER))
    audit.check("annotation/record_count", total > 0, detail=total)
    return data


# =====================================================================
# 3. The mirror check -- the defect that would not announce itself
# =====================================================================


def audit_mirror(audit: Audit, landmarks: dict | None) -> None:
    """Verified from PIXELS, independently of the landmark lane's test.

    A global mirror error inverts every downstream correction, and a
    mirrored correction still improves a symmetric metric, so it would
    not show up in any convergence number.
    """
    import numpy as np

    from factory.rc1g import silhouettes as S
    from factory.rc1g.contracts import (BILATERAL_VIEWS, ViewId,
                                        Side, mirror_of,
                                        viewer_side_of)

    # (a) the contract's own statement of the convention
    audit.check("mirror/contract_puts_character_left_on_viewer_right",
                viewer_side_of(Side.LEFT, ViewId.SHEET_FRONT)
                == "viewer-right"
                and viewer_side_of(Side.RIGHT, ViewId.SHEET_FRONT)
                == "viewer-left")

    # (b) the committed annotations obey it: image u increases to the
    #     viewer's right, so a .L landmark must sit at LARGER u than
    #     its .R mirror in a bilateral view
    if landmarks is None:
        audit.incomplete("mirror/annotations_obey_the_convention",
                         "landmarks did not load")
    else:
        violations, pairs = [], 0
        for view in sorted(BILATERAL_VIEWS, key=lambda v: v.value):
            records = landmarks["views"][view.value]["landmarks"]
            for key, record in sorted(records.items()):
                if not key.endswith(".L") or record.get("u") is None:
                    continue
                other = records.get(mirror_of(key))
                if not other or other.get("u") is None:
                    continue
                pairs += 1
                if not record["u"] > other["u"]:
                    violations.append(
                        {"pair": key, "left_u": record["u"],
                         "right_u": other["u"]})
        audit.check("mirror/annotations_obey_the_convention",
                    pairs > 0 and not violations,
                    detail={"pairs_checked": pairs,
                            "violations": violations})

    # (c) which way the head faces, read off the SILHOUETTE alone.
    #     The muzzle and chin protrude past the cranium; the side they
    #     protrude toward is the front of the face. Nothing here
    #     consults a landmark.
    facing = {}
    for view in (ViewId.SHEET_PROFILE, ViewId.SHEET_THREE_QUARTER):
        try:
            mask = np.asarray(
                S.load_masks(view)["masks"]["subject"], dtype=bool)
        except Exception as error:                   # noqa: BLE001
            audit.incomplete(f"mirror/facing_{view.value}", str(error))
            continue
        rows = np.flatnonzero(mask.any(axis=1))
        top, height = rows[0], rows[-1] - rows[0] + 1

        def extent(low, high, _mask=mask, _top=top, _h=height):
            band = _mask[_top + int(_h * low):_top + int(_h * high)]
            cols = np.flatnonzero(band.any(axis=0))
            return int(cols[0]), int(cols[-1])

        cranium = extent(0.0, 0.35)
        lower = extent(0.55, 0.95)
        right_overhang = lower[1] - cranium[1]
        left_overhang = cranium[0] - lower[0]
        facing[view.value] = {
            "cranium_x": list(cranium), "lower_face_x": list(lower),
            "protrudes_viewer_right_px": int(right_overhang),
            "protrudes_viewer_left_px": int(left_overhang),
            "faces": ("viewer-right" if right_overhang > left_overhang
                      else "viewer-left"),
        }

    # The registry's own prose states the facing direction of each
    # view. Anatomy then FIXES which side is toward the camera: a
    # character facing the viewer's right has turned its own left away,
    # so the camera sees its RIGHT side. Checked against which side the
    # annotations actually managed to position.
    expected_near = {"sheet_profile": Side.RIGHT,
                     "sheet_three_quarter": Side.LEFT}
    for view_name, expect in expected_near.items():
        record = facing.get(view_name)
        if record is None:
            continue
        implied = (Side.RIGHT if record["faces"] == "viewer-right"
                   else Side.LEFT)
        audit.check(
            f"mirror/{view_name}_near_side_from_pixels",
            implied is expect,
            detail={**record, "near_side_implied": implied.value},
            note="a head facing the viewer's right has rotated its own "
                 "left away from the camera, so the RIGHT side is the "
                 "near one")
        if landmarks is None:
            continue
        records = landmarks["views"][view_name]["landmarks"]
        near = sum(1 for k, r in records.items()
                   if k.endswith(f".{expect.value}")
                   and r.get("u") is not None)
        far_value = "L" if expect is Side.RIGHT else "R"
        far = sum(1 for k, r in records.items()
                  if k.endswith(f".{far_value}")
                  and r.get("u") is not None)
        audit.check(
            f"mirror/{view_name}_annotations_match_the_near_side",
            near > 0 and near > far,
            detail={"near_side": expect.value, "near_positioned": near,
                    "far_positioned": far})

    # (d) an entirely separate pixel witness for the profile: the one
    #     readable eye must sit toward the face, not the occiput.
    try:
        masks = S.load_masks(ViewId.SHEET_PROFILE)
        subject = np.asarray(masks["masks"]["subject"], dtype=bool)
        rgb = S.crop_rgb(ViewId.SHEET_PROFILE)
        blobs = [b for b in _components(_green(rgb) & subject)
                 if len(b) >= 5]
        if not blobs:
            audit.incomplete("mirror/profile_eye_is_on_the_face_side",
                             "no green blob inside the profile subject")
        else:
            ys = [p[0] for p in blobs[0]]
            xs = [p[1] for p in blobs[0]]
            eye_u = float(np.mean(xs)) / subject.shape[1]
            cols = np.flatnonzero(subject.any(axis=0))
            centre_u = float(cols.mean()) / subject.shape[1]
            audit.check(
                "mirror/profile_eye_is_on_the_face_side",
                eye_u > centre_u,
                detail={"eye_u": round(eye_u, 4),
                        "subject_centre_u": round(centre_u, 4),
                        "eye_v": round(float(np.mean(ys))
                                       / subject.shape[0], 4),
                        "blob_px": len(blobs[0])},
                note="the profile faces the viewer's right, so the eye "
                     "sits right of the mask's own centre; an "
                     "independent confirmation of the facing direction")
    except Exception as error:                       # noqa: BLE001
        audit.incomplete("mirror/profile_eye_is_on_the_face_side",
                         f"{type(error).__name__}: {error}")

    # (e) the frozen registry's PROSE, checked against that anatomy
    from factory.rc1g import views as V
    prose_defects = []
    profile_what = V.VIEWS[ViewId.SHEET_PROFILE]["what"]
    if "character's LEFT profile" in profile_what \
            and facing.get("sheet_profile", {}).get(
                "faces") == "viewer-right":
        prose_defects.append({
            "view": "sheet_profile",
            "prose": "the character's LEFT profile, facing the "
                     "viewer's right",
            "why": "the two clauses contradict each other. Facing the "
                   "viewer's right turns the character's own left away "
                   "from the camera, so this is the RIGHT profile. The "
                   "facing clause and the DATA agree; the side word is "
                   "mirrored.",
        })
    quarter_what = V.VIEWS[ViewId.SHEET_THREE_QUARTER]["what"]
    if "character's RIGHT eye" in quarter_what \
            and facing.get("sheet_three_quarter", {}).get(
                "faces") == "viewer-left":
        prose_defects.append({
            "view": "sheet_three_quarter",
            "key": "what",
            "prose": "turned toward the viewer's left. Only the "
                     "character's RIGHT eye reads clearly",
            "why": "turning toward the viewer's left brings the "
                   "character's own LEFT side to the camera, and the "
                   "annotations position 18 .L landmarks and 0 .R. "
                   "The side word is mirrored.",
            "corroborated_by": "factory/rc1g/landmarks.py::"
                               "_facing_sign (Wave A)",
        })
    joint = [o for o in V.VIEWS[ViewId.SHEET_CLOSEUP]["occluders"]
             if "joint" in o]
    if joint and "character's right" in joint[0]:
        prose_defects.append({
            "view": "sheet_closeup",
            "key": "occluders",
            "prose": joint[0],
            "why": "the silhouette lane re-measured it "
                   "(`silhouettes.joint_side_measurement`): the joint "
                   "meets the lip on the VIEWER's right of the muzzle "
                   "midline, and by `viewer_side_of` the viewer's "
                   "right IS the character's LEFT in a frontal view. "
                   "The side word is mirrored.",
            "corroborated_by": "factory/rc1g/silhouettes.py::"
                               "RECON_CHECKS['joint_is_on_the_"
                               "character_s_LEFT']",
            "propagates": "this string is copied verbatim into the "
                          "committed factory/rc1g/data/"
                          "reference_landmarks.json as per-view "
                          "provenance, so the mirrored wording reaches "
                          "a data artefact -- as prose, not as a value",
        })
    audit.check(
        "mirror/frozen_registry_prose_agrees_with_anatomy",
        not prose_defects, detail=prose_defects, kind=DOCUMENTATION,
        note="PROSE ONLY. Every coordinate, near_side, facing_sign and "
             "metric in the campaign uses the correct convention, and "
             "no mirrored string is ever indexed to make a decision. "
             "Three lanes have now reached this independently "
             "(landmarks, silhouettes, and this audit from pixels). "
             "Reported as a SHARED_DEFECT for the Lead; QA does not "
             "edit a frozen interface.")

    # ...and confirm the claim that it is inert, by PARSING rather than
    # grepping: "what" and "occluders" are also ordinary keys in the
    # target and correction specs, and the prose is quoted in several
    # docstrings, so a text search cannot tell a read from a mention.
    import ast

    def _reads(tree, key: str) -> list:
        found = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Subscript):
                continue
            index = node.slice
            if not (isinstance(index, ast.Constant)
                    and index.value == key):
                continue
            base = node.value
            # ...[view]["what"] -- unwrap the view index first
            if isinstance(base, ast.Subscript):
                base = base.value
            name = getattr(base, "attr", getattr(base, "id", ""))
            if name == "VIEWS":
                found.append(node.lineno)
        return found

    what_readers, occluder_readers = [], []
    for path in sorted((REPO_ROOT / "factory").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(REPO_ROOT).as_posix()
        what_readers += [f"{rel}:{n}" for n in _reads(tree, "what")]
        occluder_readers += [f"{rel}:{n}"
                             for n in _reads(tree, "occluders")]
    audit.check("mirror/the_mirrored_what_strings_are_never_read",
                not what_readers, detail=what_readers,
                note="parsed, not grepped: the two mirrored `what` "
                     "strings are quoted in docstrings and indexed "
                     "nowhere")
    audit.check(
        "mirror/occluder_prose_is_carried_as_provenance_only",
        occluder_readers == ["factory/rc1g/landmarks.py:1244"],
        detail={"reads": occluder_readers,
                "expected": ["factory/rc1g/landmarks.py:1244"]},
        kind=DOCUMENTATION,
        note="the one read copies the occluder list into the landmark "
             "output as human-readable provenance. No number is "
             "derived from it and no side is decided by it -- but it "
             "is how the mirrored closeup wording reaches a committed "
             "artefact, so it travels with the SHARED_DEFECT.")


# =====================================================================
# 4. Silhouette determinism and layer discipline
# =====================================================================


def audit_silhouettes(audit: Audit) -> None:
    import numpy as np

    from factory.rc1.pngio import read_png_info
    from factory.rc1g import silhouettes as S
    from factory.rc1g import views as V
    from factory.rc1g.contracts import VIEW_ORDER

    gold_ratios = {}
    for view in VIEW_ORDER:
        name = view.value

        # (a) re-extraction reproduces the committed bytes
        try:
            result = S.verify_committed(view)
            audit.check(f"silhouette/{name}/reextraction_matches",
                        result["matches"],
                        detail=result["mismatched_layers"])
            audit.check(
                f"silhouette/{name}/content_digest_matches_sidecar",
                result["content_digest"]
                == result["committed_content_digest"],
                detail=result["content_digest"])
        except Exception as error:                   # noqa: BLE001
            audit.incomplete(f"silhouette/{name}/reextraction_matches",
                             f"{type(error).__name__}: {error}")
            continue

        # ...and does so in a fresh interpreter too
        script = (_PRELUDE + "from factory.rc1g import silhouettes as S;"
                  "from factory.rc1g.contracts import ViewId;"
                  "print(S.extract(ViewId('%s'))['content_digest'])"
                  % name)
        try:
            first, second = _twice(script)
            audit.check(f"silhouette/{name}/extraction_deterministic",
                        first == second == result["content_digest"],
                        detail={"first": first, "second": second})
        except RuntimeError as error:
            audit.incomplete(
                f"silhouette/{name}/extraction_deterministic",
                str(error))

        loaded = S.load_masks(view)
        sidecar = loaded["sidecar"]
        crop = V.view_crop(view)
        subject = np.asarray(loaded["masks"]["subject"], dtype=bool)
        excluded = np.asarray(loaded["masks"]["excluded"], dtype=bool)
        uncertain = np.asarray(loaded["masks"]["uncertain"], dtype=bool)

        # (b) format: 0/255 greyscale at the crop's own size
        bad_format = []
        for kind in ("subject", "excluded", "uncertain"):
            path = S.mask_path(view, kind)
            info = read_png_info(path)
            if (info["width"], info["height"]) != (crop["width"],
                                                   crop["height"]):
                bad_format.append(f"{kind}:size "
                                  f"{info['width']}x{info['height']}")
            if info.get("bit_depth") not in (8, None):
                bad_format.append(f"{kind}:depth {info['bit_depth']}")
            raw = S.to_bytes(np.asarray(loaded["masks"][kind],
                                        dtype=bool))
            values = set(np.unique(raw).tolist())
            if not values <= {0, 255}:
                bad_format.append(f"{kind}:values {sorted(values)}")
            stated = (sidecar.get("mask_sha256") or {}).get(kind)
            if stated != _sha256_file(path):
                bad_format.append(f"{kind}:sha does not match sidecar")
        audit.check(f"silhouette/{name}/masks_are_binary_at_crop_size",
                    not bad_format, detail=bad_format)

        # (c) the layers are disjoint -- subject is anatomy, excluded
        #     is what is in the picture but is not
        overlaps = {
            "subject_excluded": int((subject & excluded).sum()),
            "subject_uncertain": int((subject & uncertain).sum()),
            "excluded_uncertain": int((excluded & uncertain).sum()),
        }
        audit.check(f"silhouette/{name}/layers_are_disjoint",
                    not any(overlaps.values()), detail=overlaps)
        audit.check(f"silhouette/{name}/subject_is_non_empty",
                    int(subject.sum()) > 0,
                    detail=int(subject.sum()))

        # (d) the gold hoops are genuinely outside `subject`
        rgb = S.crop_rgb(view)
        gold = _gold(rgb)
        inside = int((gold & subject).sum()) / max(1, int(subject.sum()))
        outside_layers = excluded | uncertain
        outside = (int((gold & outside_layers).sum())
                   / max(1, int(outside_layers.sum())))
        ratio = outside / inside if inside > 0 else math.inf
        gold_ratios[name] = round(ratio, 2)
        audit.check(
            f"silhouette/{name}/gold_is_outside_the_subject",
            ratio >= MIN_GOLD_CONCENTRATION_RATIO,
            detail={"gold_px_per_kpx_in_subject": round(inside * 1000, 2),
                    "gold_px_per_kpx_outside": round(outside * 1000, 2),
                    "concentration_ratio": round(ratio, 2),
                    "threshold": MIN_GOLD_CONCENTRATION_RATIO},
            note="a concentration test, not a per-pixel classifier: "
                 "warm rim light on purple skin also reads as gold, so "
                 "the question is whether gold is far denser outside "
                 "`subject`. A leaked hoop would drive this toward 1.")

    # (e) the smoke plume is not inside `subject`, and the eyes are.
    #     Both are saturated green and are NOT separable by hue, so
    #     they are told apart by size and position -- exactly the trap
    #     the frozen registry warns about.
    from factory.rc1g.contracts import ViewId
    try:
        loaded = S.load_masks(ViewId.SHEET_CLOSEUP)
        subject = np.asarray(loaded["masks"]["subject"], dtype=bool)
        rgb = S.crop_rgb(ViewId.SHEET_CLOSEUP)
        height, width = subject.shape
        blobs = _components(_green(rgb))
        plume = blobs[0] if blobs else []
        inside = sum(1 for y, x in plume if subject[y, x])
        centre_u = (sum(x for _, x in plume) / len(plume) / width
                    if plume else 0.0)
        audit.check(
            "silhouette/smoke_plume_is_not_inside_the_subject",
            len(plume) >= MIN_PLUME_PIXELS and inside == 0,
            detail={"plume_px": len(plume), "px_inside_subject": inside,
                    "plume_centroid_u": round(centre_u, 3)},
            note="the largest green component in the close-up is the "
                 "smoke; the registry places it over the viewer's "
                 "right, which its centroid confirms")
    except Exception as error:                       # noqa: BLE001
        audit.incomplete("silhouette/smoke_plume_is_not_inside_the_"
                         "subject", f"{type(error).__name__}: {error}")

    for view in (ViewId.SHEET_FRONT, ViewId.SHEET_CLOSEUP):
        try:
            loaded = S.load_masks(view)
            subject = np.asarray(loaded["masks"]["subject"], dtype=bool)
            rgb = S.crop_rgb(view)
            width = subject.shape[1]
            blobs = [b for b in _components(_green(rgb) & subject)
                     if len(b) >= 8]
            us = sorted(sum(x for _, x in b) / len(b) / width
                        for b in blobs[:2])
            audit.check(
                f"silhouette/{view.value}/eyes_are_kept_in_the_subject",
                len(blobs) >= 2 and us[0] < 0.5 < us[1],
                detail={"green_blobs_in_subject": len(blobs),
                        "two_largest_u": [round(u, 3) for u in us]},
                note="the eyes are anatomy and must survive in "
                     "`subject`; a mirror-symmetric pair astride the "
                     "midline, identified by position not by hue")
        except Exception as error:                   # noqa: BLE001
            audit.incomplete(
                f"silhouette/{view.value}/eyes_are_kept_in_the_subject",
                f"{type(error).__name__}: {error}")

    audit.check("silhouette/gold_concentration_summary", True,
                detail=gold_ratios,
                note="reported for the record")


# =====================================================================
# 5. Camera repeatability
# =====================================================================


def audit_cameras(audit: Audit, landmarks: dict | None) -> dict | None:
    from factory.rc1g import posecamera as PC
    from factory.rc1g.contracts import (CameraStatus, VIEW_ORDER,
                                        ViewId)
    from factory.rc1.contracts import digest as rc1_digest

    path = REPO_ROOT / "factory" / "rc1g" / "data" / "pose_cameras.json"
    try:
        data = PC.load_pose_cameras()
    except Exception as error:                       # noqa: BLE001
        audit.incomplete("camera/committed_file_loads",
                         f"{type(error).__name__}: {error}")
        return None

    # (a) every committed camera hashes to its own content
    drift = []
    for name, record in sorted(data.get("views", {}).items()):
        if PC.pose_digest(record) != record.get("digest"):
            drift.append(f"{name}:record")
        if rc1_digest(record["camera"]) != record.get("camera_digest"):
            drift.append(f"{name}:camera")
    audit.check("camera/committed_cameras_hash_to_themselves",
                not drift, detail=drift)

    # (b) the digest excludes itself, and does NOT exclude anything
    #     that matters -- a digest that ignored a real field would be
    #     a rubber stamp
    sample = json.loads(json.dumps(
        data["views"][ViewId.SHEET_FRONT.value]))
    before = PC.pose_digest(sample)
    sample["digest"] = "0" * 64
    audit.check("camera/digest_excludes_itself",
                PC.pose_digest(sample) == before)
    sample["camera"]["yaw_deg"] = float(
        sample["camera"].get("yaw_deg", 0.0)) + 1.0
    audit.check("camera/digest_responds_to_a_real_change",
                PC.pose_digest(sample) != before)

    # (c) a repeated fit is bit-identical, in a fresh interpreter
    for view in VIEW_ORDER:
        committed = data["views"].get(view.value)
        if committed is None:
            audit.incomplete(f"camera/{view.value}/refit_is_identical",
                             "no committed camera for this view")
            continue
        script = (_PRELUDE + "from factory.rc1g import posecamera as P;"
                  "from factory.rc1g.contracts import ViewId;"
                  "print(P.pose_digest(P.fit_pose(ViewId('%s'))))"
                  % view.value)
        try:
            first, second = _twice(script)
        except RuntimeError as error:
            audit.incomplete(f"camera/{view.value}/refit_is_identical",
                             str(error))
            continue
        audit.check(f"camera/{view.value}/refit_is_identical",
                    first == second,
                    detail={"first": first, "second": second})
        audit.check(f"camera/{view.value}/refit_matches_committed",
                    first == committed["digest"],
                    detail={"refit": first,
                            "committed": committed["digest"]})

    # (d) the file's own hash is what downstream pinned
    stated = _data("pixel_targets").get("inputs", {}).get(
        "pose_cameras_digest")
    audit.check("camera/downstream_pinned_this_exact_file",
                stated == _sha256_file(path),
                detail={"pinned": stated, "actual": _sha256_file(path)})

    # (e) the cameras were fitted against the committed annotations
    if landmarks is not None:
        audit.check("camera/fitted_against_committed_landmarks",
                    data.get("landmarks_digest") == landmarks["digest"],
                    detail=data.get("landmarks_digest"))

    # (f) an EXCLUDED view is genuinely absent from the gate, not just
    #     labelled. None are excluded at this base, so the check is
    #     that the refusal MECHANISM works -- injecting an excluded
    #     camera must empty its share of the gate set.
    excluded_views = [n for n, r in data["views"].items()
                      if r.get("status")
                      == CameraStatus.EXCLUDED_FROM_METRIC_GATE.value]
    audit.check("camera/no_view_is_excluded_at_this_base",
                not excluded_views, detail=excluded_views,
                note="recorded so the next check is understood as a "
                     "mechanism test rather than a live one")
    try:
        from factory.rc1g import pixel_targets as PT

        injected = json.loads(json.dumps(data))
        injected["views"][ViewId.SHEET_FRONT.value]["status"] = \
            CameraStatus.EXCLUDED_FROM_METRIC_GATE.value
        spec = PT.build_pixel_targets(cameras=injected)
        remaining = [t for t in PT.gate_set(spec)
                     if t["view_id"] == ViewId.SHEET_FRONT.value]
        audit.check(
            "camera/an_excluded_view_leaves_the_gate_set",
            not remaining, detail={"survivors": len(remaining)},
            note="a view marked EXCLUDED_FROM_METRIC_GATE must lose "
                 "its gate-eligible targets, not merely carry a label")
    except Exception as error:                       # noqa: BLE001
        audit.incomplete("camera/an_excluded_view_leaves_the_gate_set",
                         f"{type(error).__name__}: {error}")

    # (g) the REJECTED Wave-B cameras drive nothing
    rejected = _data("pixel_targets").get("inputs", {}).get(
        "rejected_wave_b_cameras", {})
    audit.check("camera/rejected_wave_b_cameras_are_not_used",
                rejected.get("used_here") is False
                and "REJECTED" in str(rejected.get("status", "")),
                detail=rejected,
                note="reference_cameras.json is REJECTED for "
                     "geometry-driving use by Gary's Wave-B gate")
    reference_digest = _sha256_file(
        REPO_ROOT / "factory" / "rc1g" / "data" / "reference_cameras.json")
    targets = _data("pixel_targets")
    audit.check(
        "camera/no_target_carries_a_rejected_camera_digest",
        all(t.get("camera_digest") != reference_digest
            for t in targets["targets"]),
        detail=reference_digest[:16])
    return data


# =====================================================================
# 6. Pixel target provenance -- gate criterion 7, against the artefact
# =====================================================================


def audit_pixel_targets(audit: Audit, cameras: dict | None) -> dict | None:
    from factory.rc1g import pixel_targets as PT
    from factory.rc1g.contracts import Origin, ViewId, weakest_origin

    try:
        spec = PT.load_pixel_targets()
    except Exception as error:                       # noqa: BLE001
        audit.incomplete("targets/committed_file_loads",
                         f"{type(error).__name__}: {error}")
        return None

    targets = spec["targets"]
    audit.check("targets/stored_digest_matches_content",
                PT.pixel_targets_digest(spec) == spec.get("digest"),
                detail=spec.get("digest"))

    # (a) every target carries an origin, a view and a camera digest
    thin = [t["name"] for t in targets
            if not t.get("origin") or not t.get("view_id")
            or not t.get("camera_digest") or not t.get("source")]
    audit.check("targets/every_target_names_its_evidence",
                not thin, detail=thin[:20])

    # (b) every gate-eligible target is a REFERENCE_PIXEL value
    gate = [t for t in targets if t.get("gate_eligible")]
    wrong_origin = [t["name"] for t in gate
                    if t.get("origin") != Origin.REFERENCE_PIXEL.value]
    audit.check("targets/every_gate_eligible_is_reference_pixel",
                gate and not wrong_origin,
                detail={"gate_eligible": len(gate),
                        "wrong_origin": wrong_origin})

    # (c) no WORLD_M value is gate-eligible -- a millimetre read
    #     through a LOW_CONFIDENCE camera must bind nothing
    world = [t["name"] for t in gate if t.get("basis") == "WORLD_M"]
    audit.check("targets/no_world_m_target_is_gate_eligible",
                not world, detail=world)
    derived = [t["name"] for t in gate
               if t.get("origin") == Origin.DERIVED.value]
    audit.check("targets/no_derived_value_is_gate_eligible",
                not derived, detail=derived)

    # (d) no three-quarter target is gate-eligible, and it contributes
    #     to no consensus and no conflict
    quarter = [t["name"] for t in gate
               if t.get("view_id") == ViewId.SHEET_THREE_QUARTER.value]
    audit.check("targets/no_three_quarter_target_is_gate_eligible",
                not quarter, detail=quarter)
    contributes = []
    for entry in spec.get("cross_view", []):
        for contributor in entry.get("contributors", []):
            if contributor.get("view") == \
                    ViewId.SHEET_THREE_QUARTER.value:
                contributes.append(entry["quantity"])
    audit.check("targets/three_quarter_contributes_to_no_aggregate",
                not contributes, detail=contributes,
                note="RESTRICTED_DIAGNOSTIC for every region: reported "
                     "in full, authoritative over nothing")
    unrestricted = []
    for view_name, block in spec.get("views", {}).items():
        if view_name != ViewId.SHEET_THREE_QUARTER.value:
            continue
        for region, authority in (
                block.get("authority_by_region") or {}).items():
            if authority != "RESTRICTED_DIAGNOSTIC":
                unrestricted.append(f"{region}:{authority}")
    audit.check("targets/three_quarter_is_restricted_in_every_region",
                not unrestricted, detail=unrestricted)

    # (e) every UNKNOWN names a blocking landmark
    unknowns = [t for t in targets if t.get("value") is None]
    silent = [t["name"] for t in unknowns
              if not t.get("blocked_by") and not t.get("unknown_reason")]
    audit.check("targets/every_unknown_names_its_blocker",
                unknowns and not silent,
                detail={"unknown": len(unknowns), "silent": silent[:20]},
                note="absence of evidence must not read as success")

    # (f) the four per-view camera digests are the accepted ones
    if cameras is not None:
        drift = []
        for view_name, block in spec.get("views", {}).items():
            expected = cameras["views"].get(view_name, {}).get(
                "camera_digest")
            if block.get("camera_digest") != expected:
                drift.append(view_name)
            for target in targets:
                if target["view_id"] == view_name \
                        and target.get("camera_digest") != expected:
                    drift.append(f"{view_name}/{target['name']}")
        audit.check("targets/camera_digests_are_the_accepted_cameras",
                    not drift, detail=sorted(set(drift))[:20])

    # (g) a REFERENCE_PIXEL value never came from the anatomy prior,
    #     and no prior was overwritten. Verified against
    #     feline_anatomy.TARGETS directly.
    try:
        from builder.v2 import feline_anatomy as FA

        polluted = [t["name"] for t in targets
                    if t.get("origin") == Origin.REFERENCE_PIXEL.value
                    and "feline_anatomy" in str(t.get("source", ""))]
        audit.check("targets/reference_pixel_never_cites_the_prior",
                    not polluted, detail=polluted[:20])

        band_drift = []
        comparisons = list(
            spec["compare_origins"].get("pixel_vs_prior_conflicts", []))
        for block in (spec["compare_origins"].get("by_region")
                      or {}).values():
            comparisons += block.get("compared", [])
        for entry in comparisons:
            authored = FA.TARGETS.get(entry["prior_quantity"])
            if authored is None:
                band_drift.append(
                    f"{entry['prior_quantity']}:not in TARGETS")
                continue
            if [float(authored[0]), float(authored[1])] != \
                    [float(entry["prior_band"][0]),
                     float(entry["prior_band"][1])]:
                band_drift.append(entry["prior_quantity"])
            if entry.get("prior_origin") != Origin.ANATOMY_PRIOR.value:
                band_drift.append(f"{entry['prior_quantity']}:origin")
        audit.check("targets/anatomy_priors_are_reported_unaltered",
                    not band_drift,
                    detail={"comparisons": len(comparisons),
                            "drift": sorted(set(band_drift))[:20]},
                    note="the prior is reported BESIDE the pixel value "
                         "and is never overwritten by it")

        # An UNKNOWN pixel value must yield a verdict that says no
        # comparison happened. A BAND verdict on a missing value would
        # mean the prior had been substituted for the measurement.
        band_verdicts = {"WITHIN_PRIOR_BAND", "BELOW_PRIOR_BAND",
                         "ABOVE_PRIOR_BAND"}
        backfilled = [f"{e['pixel_quantity']}/{e['view']}:{e['verdict']}"
                      for e in comparisons
                      if e.get("pixel_value") is None
                      and e.get("verdict") in band_verdicts]
        graded = [e["pixel_quantity"] for e in comparisons
                  if e.get("verdict") in band_verdicts
                  and e.get("pixel_value") is None]
        audit.check("targets/an_unknown_pixel_is_never_backfilled",
                    not backfilled and not graded,
                    detail={"comparisons": len(comparisons),
                            "unknown_pixel_values": sum(
                                1 for e in comparisons
                                if e.get("pixel_value") is None),
                            "backfilled": backfilled[:20]},
                    note="an UNKNOWN pixel value scores PIXEL_UNKNOWN "
                         "or NOT_COMPARED, never a band verdict; the "
                         "prior is never substituted for a measurement")
    except Exception as error:                       # noqa: BLE001
        audit.incomplete("targets/anatomy_priors_are_reported_"
                         "unaltered", f"{type(error).__name__}: {error}")

    # (h) weakest_origin semantics, exhaustively
    origins = list(Origin)
    wrong = []
    for a in origins:
        for b in origins:
            got = weakest_origin([a, b])
            if Origin.ANATOMY_PRIOR in (a, b):
                want = Origin.ANATOMY_PRIOR
            elif Origin.DERIVED in (a, b):
                want = Origin.DERIVED
            else:
                want = Origin.REFERENCE_PIXEL
            if got is not want:
                wrong.append(f"{a.value}+{b.value}->{got.value}")
    audit.check("targets/weakest_origin_semantics_hold", not wrong,
                detail=wrong)

    # (i) no aggregate invents a midpoint
    midpoints = []
    for entry in spec.get("cross_view", []):
        values = sorted(c["value"] for c in entry.get("contributors", [])
                        if c.get("value") is not None)
        for key in ("agreed_range", "conflict_range"):
            span = entry.get(key)
            if not span:
                continue
            if not values or [span[0], span[1]] != [values[0],
                                                    values[-1]]:
                midpoints.append(f"{entry['quantity']}/{key}")
    audit.check("targets/no_aggregate_invents_a_midpoint",
                not midpoints, detail=midpoints,
                note="a range must be the contributors' own extremes; "
                     "a midpoint is a number no view measured")
    audit.check("targets/silhouette_residuals_are_not_pooled",
                spec["silhouette_residuals"].get("pooled") is None,
                detail=spec["silhouette_residuals"].get("why_not_pooled"))

    # (j) the committed bytes rebuild exactly, in a fresh interpreter
    script = (
        _PRELUDE + "import hashlib,tempfile,pathlib;"
        "from factory.rc1g import pixel_targets as PT;"
        "p=pathlib.Path(tempfile.mkdtemp())/'pt.json';"
        "PT.write_pixel_targets(PT.build_pixel_targets(), p);"
        "print(hashlib.sha256(p.read_bytes()).hexdigest())")
    committed = _sha256_file(
        REPO_ROOT / "factory" / "rc1g" / "data" / "pixel_targets.json")
    try:
        first, second = _twice(script)
        audit.check("targets/rebuild_reproduces_the_committed_bytes",
                    first == second == committed,
                    detail={"first": first, "second": second,
                            "committed": committed})
    except RuntimeError as error:
        audit.incomplete("targets/rebuild_reproduces_the_committed_"
                         "bytes", str(error))

    counts = {
        "targets": len(targets),
        "measured": len(targets) - len(unknowns),
        "unknown": len(unknowns),
        "gate_eligible": len(gate),
    }
    audit.check("targets/evidence_shape", True, detail=counts,
                note="reported for the record")
    return spec


# =====================================================================
# 7. Metric repeatability and region attribution
# =====================================================================


def _synthetic_input(view, landmarks_digest, camera_digest,
                     mask_digest):
    from factory.rc1g.contracts import metric_input
    return metric_input(view, camera_digest=camera_digest,
                        landmarks_digest=landmarks_digest,
                        mask_digest=mask_digest,
                        render_digest="f" * 64)


def audit_metrics(audit: Audit, landmarks: dict | None,
                  cameras: dict | None) -> None:
    """Attribution is checked by INJECTING a defect whose region we
    already know, which is the only way to find out whether the
    comparator would have found it."""
    import numpy as np

    from factory.rc1g import refmetrics as RM
    from factory.rc1g import silhouettes as S
    from factory.rc1g.contracts import ViewId
    from factory.rc1.contracts import digest as rc1_digest

    if landmarks is None or cameras is None:
        audit.incomplete("metrics/attribution",
                         "landmarks or cameras did not load")
        return

    view = ViewId.SHEET_CLOSEUP
    records = landmarks["views"][view.value]["landmarks"]
    reference = [r for r in records.values() if r.get("u") is not None]
    if len(reference) < 6:
        audit.incomplete("metrics/attribution",
                         "too few positioned landmarks to compare")
        return

    masks = S.load_masks(view)
    metric = _synthetic_input(
        view, landmarks["digest"],
        cameras["views"][view.value]["camera_digest"],
        masks["sidecar"]["mask_sha256"]["subject"])

    def candidate(offsets=None):
        offsets = offsets or {}
        out = []
        for record in reference:
            du, dv = offsets.get(record["region"], (0.0, 0.0))
            out.append(RM.candidate_point(
                record["id"], view, u=record["u"] + du,
                v=record["v"] + dv,
                method="qa synthetic: reference copied, then one "
                       "region displaced by a known amount"))
        return out

    # (a) identical inputs give an identical result
    first = RM.landmark_agreement(reference, candidate(), view=view,
                                  metric_input=metric)
    second = RM.landmark_agreement(reference, candidate(), view=view,
                                   metric_input=metric)
    audit.check("metrics/identical_inputs_give_an_identical_digest",
                rc1_digest(first) == rc1_digest(second),
                detail=rc1_digest(first))

    # (b) a perfect match reads as zero, not as a small number
    worst = max((e.get("mean_norm", 0.0)
                 for e in first["regions"].values()
                 if "mean_norm" in e), default=None)
    audit.check("metrics/a_perfect_match_is_exactly_zero",
                worst == 0.0, detail=worst)

    # (c) a single-region perturbation is attributed to that region
    regions_present = sorted(
        {r["region"] for r in reference}
        & {k for k, e in first["regions"].items() if "mean_norm" in e})
    attributions, misattributed = {}, []
    for region in regions_present:
        result = RM.landmark_agreement(
            reference, candidate({region: (0.02, 0.02)}), view=view,
            metric_input=metric)
        scored = {k: e["mean_norm"] for k, e in result["regions"].items()
                  if "mean_norm" in e}
        blamed = max(scored, key=lambda k: scored[k])
        attributions[region] = blamed
        if blamed != region:
            misattributed.append(
                {"perturbed": region, "blamed": blamed,
                 "scores": {k: round(v, 5) for k, v in scored.items()
                            if v > 0}})
    audit.check("metrics/a_single_region_defect_is_attributed_to_it",
                not misattributed,
                detail={"regions_tested": regions_present,
                        "misattributed": misattributed})

    # (d) the ears are not the default culprit. They are much the
    #     largest region, so a globally-normalised error would blame
    #     them for everything.
    false_blame = [r for r, blamed in attributions.items()
                   if r != "ears" and blamed == "ears"]
    audit.check("metrics/the_ears_are_not_the_default_culprit",
                not false_blame, detail=false_blame)
    non_ear = [r for r in regions_present if r != "ears"]
    ear_noise = []
    for region in non_ear[:3]:
        result = RM.landmark_agreement(
            reference, candidate({region: (0.02, 0.02)}), view=view,
            metric_input=metric)
        ears = result["regions"].get("ears", {})
        if ears.get("mean_norm", 0.0) != 0.0:
            ear_noise.append({"perturbed": region,
                              "ears_mean_norm": ears["mean_norm"]})
    audit.check("metrics/an_untouched_ear_region_reads_exactly_zero",
                not ear_noise, detail=ear_noise)

    # (e) mirror_check is itself a comparator, so exercise it: a
    #     deliberately mirrored candidate must be caught
    try:
        mirrored = [RM.candidate_point(
            r["id"], view, u=1.0 - r["u"], v=r["v"],
            method="qa synthetic: horizontally mirrored on purpose")
            for r in reference]
        clean = RM.mirror_check(reference, candidate(), view=view,
                                metric_input=metric)
        flipped = RM.mirror_check(reference, mirrored, view=view,
                                  metric_input=metric)
        audit.check(
            "metrics/mirror_check_catches_a_mirrored_candidate",
            json.dumps(clean, sort_keys=True, default=str)
            != json.dumps(flipped, sort_keys=True, default=str),
            detail={"clean": clean.get("verdict", clean.get("suspect")),
                    "mirrored": flipped.get(
                        "verdict", flipped.get("suspect"))},
            note="a mirrored correction still improves a symmetric "
                 "metric, so the comparator must catch the flip itself")
    except Exception as error:                       # noqa: BLE001
        audit.incomplete(
            "metrics/mirror_check_catches_a_mirrored_candidate",
            f"{type(error).__name__}: {error}")

    # (f) excluded and uncertain pixels are genuinely excluded, not
    #     merely passed in
    try:
        subject = np.asarray(masks["masks"]["subject"], dtype=bool)
        excluded = np.asarray(masks["masks"]["excluded"], dtype=bool)
        uncertain = np.asarray(masks["masks"]["uncertain"], dtype=bool)
        polluted = subject | excluded
        guarded = RM.silhouette_agreement(
            subject, polluted, view=view, metric_input=metric,
            excluded=excluded, uncertain=uncertain)
        naive = RM.silhouette_agreement(
            subject, polluted, view=view, metric_input=metric)
        audit.check(
            "metrics/excluded_pixels_are_genuinely_excluded",
            guarded["iou"] == 1.0 and naive["iou"] < 1.0,
            detail={"iou_with_exclusion": guarded["iou"],
                    "iou_without": naive["iou"],
                    "ignored_px": guarded["exclusion"]["ignored_px"]},
            note="a candidate that covers every excluded pixel must "
                 "score perfectly once the exclusion is applied, and "
                 "imperfectly without it -- otherwise the masks are "
                 "decoration")
    except Exception as error:                       # noqa: BLE001
        audit.incomplete("metrics/excluded_pixels_are_genuinely_"
                         "excluded", f"{type(error).__name__}: {error}")

    # (g) the same comparison, run in a fresh interpreter
    script = (
        _PRELUDE +
        "from factory.rc1g import refmetrics as RM, landmarks as L,"
        " silhouettes as S, posecamera as P;"
        "from factory.rc1g.contracts import ViewId, metric_input;"
        "from factory.rc1.contracts import digest;"
        "v=ViewId.SHEET_CLOSEUP; d=L.load_landmarks();"
        "recs=[r for r in d['views'][v.value]['landmarks'].values()"
        " if r.get('u') is not None];"
        "c=P.load_pose_cameras()['views'][v.value]['camera_digest'];"
        "m=S.load_masks(v)['sidecar']['mask_sha256']['subject'];"
        "mi=metric_input(v, camera_digest=c, landmarks_digest=d['digest'],"
        " mask_digest=m, render_digest='f'*64);"
        "cand=[RM.candidate_point(r['id'], v, u=r['u'], v=r['v'],"
        " method='qa synthetic') for r in recs];"
        "print(digest(RM.landmark_agreement(recs, cand, view=v,"
        " metric_input=mi)))")
    try:
        fresh_first, fresh_second = _twice(script)
        audit.check("metrics/repeatable_across_processes",
                    fresh_first == fresh_second == rc1_digest(first),
                    detail={"first": fresh_first, "second": fresh_second,
                            "in_process": rc1_digest(first)})
    except RuntimeError as error:
        audit.incomplete("metrics/repeatable_across_processes",
                         str(error))


# =====================================================================
# 8. Parameter split identity -- AF-RC1G measures, it corrects nothing
# =====================================================================


def audit_parameters(audit: Audit) -> None:
    script = (
        _PRELUDE + "import json,hashlib;"
        "from builder.v2 import beeruz_assembly as B, feline_head2 as H;"
        "a=B.build_beeruz_avatar(head_module=H);"
        "p=json.dumps({'verts':[[round(c,9) for c in v] for v in"
        " a['verts']],'faces':[list(f) for f in a['faces']]},"
        "sort_keys=True,separators=(',',':'));"
        "print(hashlib.sha256(p.encode()).hexdigest())")
    try:
        first, second = _twice(script)
        audit.check("parameters/geometry_hash_is_unchanged",
                    first == second == GEOMETRY_HASH,
                    detail={"built": first, "expected": GEOMETRY_HASH},
                    note="no Beeruz geometry may change in AF-RC1G")
    except RuntimeError as error:
        audit.incomplete("parameters/geometry_hash_is_unchanged",
                         str(error))

    try:
        from builder.v2 import feline_anatomy as FA

        audit.check("parameters/anatomy_report_digest_is_unchanged",
                    _plain_digest(FA.report()) == ANATOMY_REPORT_DIGEST,
                    detail=_plain_digest(FA.report()))
        checks = FA.validate()
        passing = sum(1 for c in checks if c.get("ok"))
        audit.check("parameters/anatomy_self_checks_are_84_of_84",
                    len(checks) == ANATOMY_CHECK_COUNT
                    and passing == ANATOMY_CHECK_COUNT,
                    detail={"checks": len(checks), "ok": passing,
                            "failing": [c["name"] for c in checks
                                        if not c.get("ok")]})
    except Exception as error:                       # noqa: BLE001
        audit.incomplete("parameters/anatomy_report_digest_is_"
                         "unchanged", f"{type(error).__name__}: {error}")

    # the pose/morphology partition is complete and non-overlapping --
    # the split that stops a camera absorbing a shape error
    try:
        from factory.rc1g import posecamera as PC

        PC._check_partition()
        anchors = set(PC.POSE_ANCHORS)
        morphology = set(PC.MORPHOLOGY_TARGETS)
        overlap = sorted(anchors & morphology)
        audit.check("parameters/pose_and_morphology_do_not_overlap",
                    not overlap,
                    detail={"pose_anchors": len(anchors),
                            "morphology_targets": len(morphology),
                            "overlap": overlap},
                    note="a camera that could fit an ear tip would "
                         "absorb the very shape error being measured")
        audit.check("parameters/partition_self_check_passes", True)
    except Exception as error:                       # noqa: BLE001
        audit.incomplete("parameters/partition_self_check_passes",
                         f"{type(error).__name__}: {error}")


# =====================================================================
# 9. Ledger immutability
# =====================================================================


def audit_ledger(audit: Audit, scratch: Path) -> None:
    import shutil

    from factory.rc1 import contracts as C
    from factory.rc1 import ledger as L

    root = scratch / "ledger"
    root.mkdir(parents=True, exist_ok=True)
    name = "qa-rc1g-probe"
    if (root / name).exists():
        shutil.rmtree(root / name)
    try:
        L.open_campaign(root, name, target_digest="a" * 64,
                        rights={"mode": C.RightsMode.OWNED_ORIGINAL.value})
        record = {field: None for field in L.REQUIRED_FIELDS}
        record["decision"] = "qa-rc1g probe"
        record["parent_iteration"] = None
        L.append_iteration(root / name, record)
    except Exception as error:                       # noqa: BLE001
        audit.incomplete("ledger/probe_campaign",
                         f"{type(error).__name__}: {error}")
        return

    try:
        L.append_iteration(root / name, dict(record), index=0)
        audit.check("ledger/an_iteration_cannot_be_overwritten", False,
                    note="an iteration was overwritten")
    except C.ImmutabilityError:
        audit.check("ledger/an_iteration_cannot_be_overwritten", True)

    audit.check("ledger/a_clean_campaign_verifies",
                L.verify_campaign(root / name) == [])

    path = root / name / "iteration-000" / L.ITERATION_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    data["geometry_hash"] = "tampered"
    path.write_text(json.dumps(data), encoding="utf-8")
    problems = L.verify_campaign(root / name)
    audit.check("ledger/tampering_is_detected", bool(problems),
                detail=problems)

    try:
        L.stop(root / name, C.StopReason.CONVERGED,
               note="Gary approved this")
        audit.check("ledger/the_ledger_has_no_approval_authority",
                    False,
                    note="the ledger recorded a human approval")
    except L.LedgerError:
        audit.check("ledger/the_ledger_has_no_approval_authority", True)


# =====================================================================
# 10. Ownership and canonical safety
# =====================================================================


def _is_ancestor(a: str, b: str) -> bool:
    return subprocess.run(["git", "merge-base", "--is-ancestor", a, b],
                          cwd=REPO_ROOT,
                          capture_output=True,
                          env=git_env()).returncode == 0


def audit_ownership(audit: Audit, campaign_base: str) -> None:
    """Did each branch touch only what its manifest declared?

    The scope question is about the WORKER's commits, so it has to be
    asked from the point the worker actually started. Three lanes were
    launched from the post-B2 freeze while the manifests COMMITTED at
    that freeze still carry a Wave-A-era `base_sha`, so a literal
    `base_sha..branch` diff attributes every one of the Lead's
    intervening integration commits to the worker. That is the known
    relaunch trap, and reading it as a scope violation would blame a
    worker for the Lead's own merges.

    So the diff is taken from the TIGHTEST base that is still a genuine
    lower bound on the worker's own work, and the staleness is reported
    as its own check rather than quietly absorbed.

    Scope note: this reads the manifests as committed in THIS
    worktree, which is pinned at the campaign base. The launcher may
    since have rebased the main repo's live copies -- an audit does not
    reach outside its own worktree to find out, so the finding is about
    the committed record, not about what the broker is running on.
    """
    import manifest as M

    manifests = []
    for task in AF_RC1G_TASKS:
        path = REPO_ROOT / "agents" / "tasks" / f"{task}.json"
        if not path.exists():
            audit.incomplete(f"ownership/{task}", "manifest is missing")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        manifests.append(data)
        errors = M.validate_manifest(data)
        audit.check(f"ownership/{task}/manifest_valid", not errors,
                    detail=errors)
        audit.check(f"ownership/{task}/canonical_write_is_false",
                    data.get("canonical_write") is False,
                    detail=data.get("canonical_write"))

        branch = data["branch"]
        declared = data["base_sha"]
        try:
            cut_from_campaign_base = _is_ancestor(campaign_base, branch)
            stale = (cut_from_campaign_base
                     and declared != campaign_base
                     and _is_ancestor(declared, campaign_base))
            effective = campaign_base if stale else declared
            audit.check(
                f"ownership/{task}/manifest_base_sha_is_current",
                not stale,
                detail={"declared": declared,
                        "branch_was_cut_from": campaign_base},
                kind=DOCUMENTATION,
                note="the lane was launched from the post-B2 freeze, "
                     "but the manifest COMMITTED at that freeze still "
                     "names a Wave-A-era base. Bookkeeping, not a "
                     "scope breach -- but it makes a literal diff "
                     "blame the worker for the Lead's merges. The "
                     "main repo's live copy may already be rebased; "
                     "this audit reads only its own worktree.")

            scoped = dict(data, base_sha=effective)
            touched = _git("diff", "--name-only",
                           f"{effective}..{branch}").splitlines()
            violations = M.diff_scope_violations(scoped, REPO_ROOT,
                                                 branch)
        except Exception as error:                   # noqa: BLE001
            # an unanswerable diff must never read as a clean one
            audit.incomplete(f"ownership/{task}/diff_scope",
                             f"{type(error).__name__}: {error}")
            continue
        audit.check(f"ownership/{task}/diff_scope", not violations,
                    detail={"base_used": effective,
                            "base_declared": declared,
                            "touched": touched,
                            "violations": violations})

    conflicts = M.namespace_conflicts(manifests)
    audit.check("ownership/no_two_manifests_conflict", not conflicts,
                detail=conflicts)


def audit_canonical(audit: Audit, base_sha: str) -> None:
    for witness in CANONICAL_WITNESSES:
        path = REPO_ROOT / witness
        if not path.exists():
            audit.incomplete(f"canonical/{witness}", "missing")
            continue
        try:
            changed = _git("diff", "--name-only", f"{base_sha}..HEAD",
                           "--", witness).strip()
        except subprocess.CalledProcessError as error:
            audit.incomplete(f"canonical/{witness}", str(error))
            continue
        audit.check(f"canonical/{witness}/unchanged", changed == "",
                    detail=changed)

    provenance = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
                  / "data" / "production_base" / "provenance.json")
    if provenance.exists():
        revision = json.loads(
            provenance.read_text(encoding="utf-8")).get(
                "geometry_revision")
        audit.check("canonical/production_revision_pointer",
                    revision == "lb1-r9-body", detail=revision)
    else:
        audit.incomplete("canonical/production_revision_pointer",
                         "provenance.json is missing")

    dirty = [line for line in _git("status", "--porcelain=v1"
                                   ).splitlines()
             if "builds/" not in line]
    audit.check("canonical/working_tree_clean_outside_builds",
                not dirty, detail=dirty,
                note="builds/ is gitignored and is this lane's own "
                     "output namespace")


def audit_authority(audit: Audit, spec: dict | None,
                    cameras: dict | None) -> None:
    """AF-RC1G may not have recorded a visual approval anywhere."""
    phrases = ("gary approved", "visually approved",
               "promoted to production", "approved for production",
               "gate passed", "is approved")
    claims = []
    roots = [REPO_ROOT / "factory" / "rc1g",
             REPO_ROOT / "builds" / "_agents"]
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*.json"):
            try:
                text = path.read_text(encoding="utf-8").lower()
            except (UnicodeDecodeError, OSError):
                continue
            for phrase in phrases:
                if phrase in text:
                    claims.append({
                        "file": str(path.relative_to(REPO_ROOT)),
                        "phrase": phrase})
    audit.check("authority/no_approval_is_claimed", not claims,
                detail=claims[:20])

    for name, payload in (("pixel_targets", spec),
                          ("pose_cameras", cameras)):
        if payload is None:
            continue
        note = str(payload.get("candidate_note", ""))
        audit.check(f"authority/{name}_declares_the_candidate_a_wip",
                    "unapproved" in note.lower(), detail=note[:160])

    if spec is not None:
        rights = spec.get("rights", {})
        audit.check("authority/rights_posture_is_owned_original",
                    rights.get("mode") == "OWNED_ORIGINAL"
                    and rights.get("exact_reproduction") is False,
                    detail=rights)
        audit.check("authority/commercial_use_is_not_cleared",
                    rights.get("commercial_cleared") is False,
                    detail=rights.get("commercial_cleared"))
        audit.check("authority/protected_character_constraint_active",
                    rights.get("protected_character_constraint")
                    == "ACTIVE",
                    detail=rights.get("protected_character_constraint"))
        audit.check(
            "authority/similarity_never_overrides_originality",
            "never overrides an originality constraint"
            in str(rights.get("note", "")).lower(),
            detail=rights.get("note"))


# =====================================================================
# 11. The findings carried out of Wave B2
# =====================================================================


def audit_carried_findings(audit: Audit) -> list:
    """F1 is a live HIGH defect in a pinned AF-RC1 input that no Wave C
    lane may edit. Re-checked, not routed around and not fixed."""
    import numpy as np

    from factory.rc1 import camera as K
    from factory.rc1 import targets as T
    from factory.rc1.contracts import Basis, Confidence, ViewRole
    from factory.rc1g import pixel_targets as PT
    from factory.rc1g.contracts import ViewId

    findings = []

    # F1: does convert_image_to_world still invert the scale? Proved by
    # a round trip through the projector that DEFINES subject_scale.
    try:
        scale = 2.5
        camera = K.camera("front", yaw_deg=0.0, pitch_deg=0.0,
                          subject_scale=scale,
                          target=np.zeros(3, dtype=float))
        world_m = 0.10
        points = np.array([[0.0, 0.0, 0.0], [world_m, 0.0, 0.0]],
                          dtype=float)
        image = K.project(camera, points)
        image_len = float(abs(image[1][0] - image[0][0]))
        record = T.measurement(
            "qa_probe", image_len, Basis.IMAGE_NORM,
            Confidence.MEASURED, source="qa", provenance="qa probe",
            view=ViewRole.FRONT)
        converted = T.convert_image_to_world(record, camera)["value"]
        error_factor = converted / world_m
        round_trips = abs(error_factor - 1.0) <= 1e-9
        findings.append({
            "id": "F1", "severity": "HIGH",
            "state": "FIXED" if round_trips else "UNFIXED",
            "where": "factory/rc1/targets.py::convert_image_to_world",
            "what": "it MULTIPLIED by subject_scale where "
                    "rc1.camera.project defines subject_scale as image "
                    "units per world metre, so the conversion must "
                    "DIVIDE. Repaired by the Avatar Lead after Wave C; "
                    "this probe now guards the repair instead of "
                    "reporting the defect.",
            "round_trip": {"world_m_in": world_m,
                           "image_norm": round(image_len, 9),
                           "world_m_out": round(converted, 9),
                           "error_factor": round(error_factor, 6),
                           "error_factor_when_defective": scale ** 2},
            "owner": "the Avatar Lead; factory/rc1/ is forbidden to "
                     "both Wave C lanes",
        })
        audit.check("findings/f1_image_to_world_round_trips",
                    round_trips, detail=findings[-1]["round_trip"],
                    note="the conversion must be the exact inverse of "
                         "camera.project. A factor of subject_scale**2 "
                         "here is F1 returning.")
    except Exception as error:                       # noqa: BLE001
        audit.incomplete("findings/f1_reconfirmed_unfixed_in_rc1",
                         f"{type(error).__name__}: {error}")

    # ...and AF-RC1G does not reach it: its own conversion divides.
    try:
        cameras = {"subject_scale": 2.0}
        got = PT.image_to_world_m(1.0, cameras, ViewId.SHEET_FRONT)
        from factory.rc1g import refmetrics as RM
        want = (1.0 / RM.view_aspect(ViewId.SHEET_FRONT)) / 2.0
        audit.check("findings/rc1g_does_not_route_through_f1",
                    abs(got - want) < 1e-12,
                    detail={"image_to_world_m": got, "expected": want},
                    note="AF-RC1G divides by subject_scale, so the "
                         "defect is reported rather than propagated")
    except Exception as error:                       # noqa: BLE001
        audit.incomplete("findings/rc1g_does_not_route_through_f1",
                         f"{type(error).__name__}: {error}")

    source = (REPO_ROOT / "factory" / "rc1g"
              / "pixel_targets.py").read_text(encoding="utf-8")
    audit.check("findings/rc1g_never_calls_the_defective_converter",
                "convert_image_to_world" not in source.replace(
                    "`factory.rc1.targets.convert_image_to_world`", ""
                ).replace(
                    "`rc1.targets.convert_image_to_world`", ""),
                note="named in prose to explain the divergence, never "
                     "called")
    return findings


# =====================================================================


def _grounding(audit: Audit) -> dict:
    """The question the Lead actually asked: is the reference grounding
    trustworthy enough to drive automatic geometry correction?

    Answered separately from the strict verdict, because the two are
    not the same question and collapsing them would hide which one
    failed. A mirrored word in a docstring is a real defect and stays a
    FAILURE; it is not, on its own, a reason to distrust a measurement
    that was re-derived from pixels and matched.
    """
    blocking = audit.measurement_failures + audit.incompletes
    trustworthy = not blocking
    return {
        "trustworthy_enough_to_drive_geometry_correction": trustworthy,
        "blocking_failures": [c["name"] for c in blocking],
        "documentation_failures": [
            c["name"] for c in audit.failed
            if c.get("kind") == DOCUMENTATION],
        "answer": (
            "YES, with the standing conditions below. Every binding in "
            "the chain sheet -> annotations -> silhouettes -> cameras "
            "-> targets was re-derived independently in a fresh "
            "interpreter and reproduced its committed digest, the "
            "mirror convention was confirmed from PIXELS rather than "
            "from the landmark lane's own test, and gate criterion 7 "
            "holds against the real artefact."
            if trustworthy else
            "NO. At least one measurement-class check failed or could "
            "not be completed, and a correction driven from an "
            "instrument in that state would move geometry on evidence "
            "nobody has verified."),
        "standing_conditions": [
            "The four cameras remain LOW_CONFIDENCE. No millimetre "
            "value converted through one binds anything, and none is "
            "gate-eligible.",
            "sheet_three_quarter is RESTRICTED_DIAGNOSTIC for every "
            "region: reported in full, authoritative over nothing.",
            "131 of 256 targets are UNKNOWN. The gate set is 89 "
            "dimensionless REFERENCE_PIXEL targets, and correction "
            "may be driven from those only.",
            "rear_front_ratio is verdict C: occiput.C is occluded in "
            "all four views, the 25% architecture bound is KEPT, and "
            "the question is Gary's to settle.",
            "The ears are the largest candidate-vs-reference residual "
            "in three of four views while every prior-comparable ear "
            "ratio sits inside its authored band. The evidence points "
            "at the built head, not at the target bands.",
            "F1 remains an unfixed HIGH defect in factory/rc1/. "
            "AF-RC1G does not route through it; anything else that "
            "converts image lengths to world space does.",
            "A PASS here approves nothing. feline-head-2.0.0 is an "
            "unapproved WIP, LB-3 stays BLOCKED, and Gary is the "
            "visual gate.",
        ],
    }


def _verdict_note(audit: Audit) -> str:
    if audit.incompletes:
        return ("FAIL. A check that could not be completed is a "
                "failure: absence of evidence is not success.")
    if audit.failed:
        return ("FAIL. See `failed` for every check that did not hold, "
                "and `grounding` for whether the failures bear on the "
                "measurement or only on what a reader is told.")
    return ("PASS. The chain from the sheet's bytes to the pixel "
            "targets holds, and every determinism, provenance, "
            "attribution and ownership check was completed and held.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--base-sha", default=DEFAULT_BASE_SHA)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    audit = Audit()
    sheet = audit_reference_binding(audit)
    landmarks = audit_annotations(audit)
    audit_mirror(audit, landmarks)
    audit_silhouettes(audit)
    cameras = audit_cameras(audit, landmarks)
    spec = audit_pixel_targets(audit, cameras)
    audit_metrics(audit, landmarks, cameras)
    audit_parameters(audit)
    audit_ledger(audit, out / "scratch")
    audit_ownership(audit, args.base_sha)
    audit_canonical(audit, args.base_sha)
    audit_authority(audit, spec, cameras)
    findings = audit_carried_findings(audit)

    verdict = "PASS" if not audit.failed else "FAIL"
    record = {
        "schema_version": QA_RC1G_VERSION,
        "verdict": verdict,
        "verdict_note": _verdict_note(audit),
        "base_sha": args.base_sha,
        "sheet": sheet,
        "checks_run": len(audit.checks),
        "checks_failed": len(audit.failed),
        "checks_incomplete": len(audit.incompletes),
        "checks_failed_measurement": len(audit.measurement_failures),
        "failed": audit.failed,
        "checks": audit.checks,
        "grounding": _grounding(audit),
        "carried_findings": findings,
        "stance": "Independent verification. QA repairs nothing, and a "
                  "check that could not be completed is recorded as a "
                  "FAILURE, never as a pass.",
        "scope": "This audit says whether the reference grounding is "
                 "sound enough to drive automatic geometry correction. "
                 "It does not and cannot say any head looks good: "
                 "feline-head-2.0.0 is an unapproved WIP and Gary is "
                 "the visual gate.",
    }
    (out / "qa-rc1g.json").write_text(
        json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    grounding = record["grounding"]
    print(json.dumps({
        "verdict": verdict,
        "checks_run": len(audit.checks),
        "checks_failed": len(audit.failed),
        "checks_failed_measurement": len(audit.measurement_failures),
        "checks_incomplete": len(audit.incompletes),
        "failed": [f"{c['name']} [{c.get('kind')}]"
                   for c in audit.failed],
        "grounding_is_trustworthy": grounding[
            "trustworthy_enough_to_drive_geometry_correction"],
        "out": str(out)}, indent=2))
    if audit.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
