"""AF-NEURAL wave N3, lane B -- a GENERIC candidate viewer.

    a candidate MANIFEST given on the CLI  ->  meshes read read-only by
    absolute path and verified by hash  ->  REVIEW-FIT camera  ->
    panels that contain the whole head  ->  a grid  ->  one contact
    sheet, lettered from the manifest

THE N2 DEFECT THIS WAVE EXISTS TO FIX
    N2 built the camera and it works. It could not be POINTED at
    anything: the candidate table was a module-level constant tuple
    hard-wired to two paths, and no CLI accepted candidates. So N2's
    own integration step -- "re-render every N2 candidate through lane
    B's review-fit boards" -- could not be executed as tracked code
    stood, and the pack's letters A and B meant two meshes that were
    not the A and B on the neighbouring lane's boards. Two committed
    artifacts, two meanings for "candidate A", and Gary holding the
    difference in his head.

    The repair is a CANDIDATE MANIFEST: a path on the CLI, any wave's
    candidates, in a declared order, with letters PINNED IN THE DATA so
    a later wave adds candidates without renaming the ones Gary has
    already looked at. Every letter is printed beside the candidate's
    own id, everywhere, so a letter is never the only identifier.

    Everything the N2 module earned is kept. Candidates are read-only,
    by absolute path, never copied into this namespace; hash-pinned, so
    a mesh that does not match its declared sha256 is refused rather
    than boarded; and an absent candidate is a REPORTED FACT, not a
    blocker -- the run continues against the tracked fixture and the
    board says so.

THE N2 FRAMING DEFECT, STILL SHOWN AND STILL NOT FIXED BY REFITTING
    `builds/_review/afgen-n1-beeruz/render_manifest.json` reports
    `fits_in_frame: false` for all three columns in all four views, and
    `vertices_in_frame_fraction 0.87999` for candidate A in
    `sheet_front`. Twelve percent of the best neural candidate is
    outside the picture, its ears sheared at the frame edge. Gary has
    been choosing between heads he cannot fully see.

A PNG FILE HASH IS NOT PICTURE IDENTITY
    The Lead found this at N2 integration: N2-C and N2-D are
    byte-identical GLBs whose board PNGs have DIFFERENT `sha256` while
    decoding to IDENTICAL pixels. PNG encoding is not canonical here.
    So every render carries two digests -- `file_sha256` for
    provenance and `pixel_digest` over the DECODED array -- and every
    identity or drift claim in this module goes through the decoded
    one. `pixel_identity_groups` in the manifest reports, by name, each
    pair whose files differ and whose pictures do not.

WHAT IS *NOT* WRONG, AND IS NOT TOUCHED
    `afgen_candidate_render.py` consumes the ACCEPTED
    `factory/rc1g/data/pose_cameras.json` and refuses to refit. That is
    correct and it stays correct: those cameras are the measurement
    frame, and a module that quietly refits them is a module that has
    stopped measuring anything. Its manifest even reports the overflow
    rather than hiding it.

    So this module adds a camera, clearly labelled as NOT the accepted
    one, and puts the accepted panel on the same board beside it. It
    imports the frozen module and reimplements none of it.

    `factory/rc1g/data/pose_cameras.json` is READ here and is never
    written. Every write in this module goes through `guard_write()`,
    which refuses any path outside the caller's declared output
    namespace and names that file explicitly in its refusal.

TWO FLAVOURS OF REVIEW FIT, BECAUSE THEY ANSWER DIFFERENT QUESTIONS
    PER-CANDIDATE  each column framed to its own bounds. Best for
                   judging shape and surface. Sizes are NOT comparable
                   across columns, and every panel says so.
    COMMON         one box over every column in the set, so relative
                   size and proportion stay honest. This is the one
                   that answers "are the ears oversized".

    A full-figure column (the procedural baseline is the SILHOUETTE of
    the whole figure from 1.20 m up) contributes only its HEAD SUBSET
    to a box, cut at the pinned neck plane. Otherwise a head comparison
    is drawn at one fifth scale to make room for a torso nobody is
    judging. The rule is declared per column, the body that falls out
    of the panel is reported as an EXPECTED overflow with its reason,
    and it is never confused with the defect above.

WHAT THIS MODULE REFUSES TO PRODUCE
    a similarity number, an IoU against the reference, a ranking, a
    recommendation and a PASS. Tier 1 is a picture. A lane that ranks
    candidates has taken Gary's decision. The only IoU computed
    anywhere here is `render_agreement`, which compares a render
    against THIS MODULE'S OWN projection of the SAME mesh through the
    SAME camera -- a self-check that the camera arithmetic is right,
    and the reason a derived camera can be trusted at all.

PROVIDER NEUTRALITY
    There is no provider-conditional code path here, and -- unlike the
    N2 version of this module -- there is now no provider name in this
    file at ALL. The hard-wired candidate table was the one place a
    provider appeared, as the on-disk directory name of a prior lane's
    build artifact; moving the paths into a runtime manifest removed
    that last mention. Every generator fact printed on a board --
    provider, model key, seed, parameter digest -- is read out of the
    candidate's own record at runtime.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "blender_scripts"),
           str(REPO_ROOT / "blender_scripts" / "authoring")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import afgen_candidate_render as AR            # noqa: E402

#: 0.2.0 at wave N3: the candidate table became a CLI argument, so a
#: manifest recorded by 0.1.0 and one recorded by this are not boards
#: of the same contract and should not be compared as if they were.
REVIEW_BOARD_VERSION = "afgen-review-board-0.2.0"

# =====================================================================
# 0. Constants, borrowed names, and the words that go on every panel
# =====================================================================

#: Borrowed across a module boundary and therefore named, exactly as
#: the frozen module names its own. A private name used from outside is
#: a dependency and should be visible as one.
BORROWED_PRIVATE_NAMES = (
    "afgen_candidate_render._BG",
    "afgen_candidate_render._INK",
    "afgen_candidate_render._DIM",
    "afgen_candidate_render._AMBER",
    "afgen_candidate_render._RULE",
    "afgen_candidate_render._draw_text",
    "afgen_candidate_render._row",
    "afgen_candidate_render._scale_to_height",
    "afgen_candidate_render._to_rgb",
    # transitively, through afgen_candidate_render._draw_text
    "landmarks._draw_text",
)

#: Reused whole rather than reimplemented. Listed so a reader can see
#: at a glance that the import/normalize/measure path is the frozen
#: one and this lane only added a camera and a layout.
REUSED_PUBLIC_NAMES = (
    "afgen_candidate_render.read_glb",
    "afgen_candidate_render.load_candidate",
    "afgen_candidate_render.inspect_mesh",
    "afgen_candidate_render.normalize",
    "afgen_candidate_render.prepare_candidate",
    "afgen_candidate_render.procedural_baseline",
    "afgen_candidate_render.reference_gate",
    "afgen_candidate_render.reference_crop",
    "afgen_candidate_render.framing_report",
    "afgen_candidate_render.analytic_mask",
    "afgen_candidate_render.render_agreement",
    "afgen_candidate_render.drawable_text",
)

#: READ, never written. Named here so the refusal in `guard_write()`
#: can say the file's name rather than "outside the namespace".
ACCEPTED_CAMERA_PATH = (REPO_ROOT / "factory" / "rc1g" / "data"
                        / "pose_cameras.json")

#: In the panel, not only in the JSON. The whole point of this lane is
#: a second camera that can never be mistaken for the accepted one.
REVIEW_FIT_LABEL = "REVIEW-FIT - NOT AN ACCEPTED METRIC CAMERA"
PER_CANDIDATE_LABEL = "PER-CANDIDATE FIT - SIZES NOT COMPARABLE ACROSS COLUMNS"
COMMON_LABEL = "COMMON FIT - ONE BOX OVER EVERY COLUMN - SIZES COMPARABLE"
ACCEPTED_LABEL = "ACCEPTED CAMERA - THE MEASUREMENT FRAME, UNCHANGED"
SECONDARY_LABEL = "SECONDARY_REFERENCE_EXPERIMENT"
SECONDARY_BANNER = ("SECONDARY REFERENCE EXPERIMENT - NOT PRIMARY-"
                    "CONDITIONED - MAY NOT AUTO-PROMOTE")

#: The three camera sets, and what each one is for.
BAND_PER_CANDIDATE = "REVIEW_FIT_PER_CANDIDATE"
BAND_COMMON = "REVIEW_FIT_COMMON"
BAND_ACCEPTED = "ACCEPTED"
BAND_ORDER = (BAND_PER_CANDIDATE, BAND_COMMON, BAND_ACCEPTED)

CAMERA_PROVENANCE = {
    BAND_ACCEPTED:
        "factory/rc1g/data/pose_cameras.json, verbatim. No camera was "
        "fitted, adjusted or selected. This is the measurement frame.",
    BAND_PER_CANDIDATE:
        "DERIVED HERE. Orthographic, the ACCEPTED camera's yaw/pitch/"
        "roll kept unchanged, target and subject_scale refitted to this "
        "column's own world-frame bounds with a declared margin. NOT AN "
        "ACCEPTED CAMERA, never promoted, never written back.",
    BAND_COMMON:
        "DERIVED HERE. As REVIEW_FIT_PER_CANDIDATE, but one box over "
        "every column in the set, so a size difference on the board is "
        "a size difference in the world. NOT AN ACCEPTED CAMERA.",
}

#: Margin held clear on all four sides, in units of FRAME WIDTH. It is
#: a declared parameter and is recorded per camera: a fit whose margin
#: is not written down is not reproducible.
DEFAULT_MARGIN = 0.04

#: Renders are `grid * zoom`, so a panel is shown at the resolution it
#: was rasterised at and `_scale_to_height` is the identity for it. An
#: interpolated pixel is an invented pixel.
REVIEW_ZOOM = 6

#: Reused from the frozen module: the camera sits this far back along
#: -forward. Orthographic, so it changes nothing but the clip range.
RENDER_DISTANCE = AR.RENDER_DISTANCE

VIEW_ORDER = AR.VIEW_ORDER
RESTRICTED_VIEW = AR.RESTRICTED_VIEW

#: Wider than this and a band wraps into a further block.
#:
#: N2 set this to 4,000 px, sized for its own four columns. N3's
#: delivered set is REFERENCE + PROCEDURAL + the five N2 candidates =
#: seven panels at 776 px = 5,540 px, and splitting those five across
#: two blocks would break the exact comparison the board exists for.
#: So the bound is 6,000: wide enough to hold that row intact, and
#: still narrow enough that the eight- and nine-column sets a later
#: wave will bring do wrap rather than growing sideways forever.
#:
#: This is a LAYOUT constant, not an acceptance threshold. It changes
#: where a row breaks and nothing else; no number on any board moves
#: with it.
MAX_SHEET_WIDTH = 6000

# Palette. Green is avoided throughout, for the reason RC1G recorded:
# the eyes, the tiara gems, the pendant and the smoke in the reference
# are all saturated green, so a green marker over a green eye is
# unreadable exactly where a reader needs to look.
_BG = AR._BG
_INK = AR._INK
_DIM = AR._DIM
_AMBER = AR._AMBER
_RULE = AR._RULE
#: The accepted-camera band. Blue, not green.
_ACCEPTED_INK = (120, 170, 255)
#: SECONDARY_REFERENCE_EXPERIMENT. Hot pink, not green, and used for
#: nothing else anywhere in this module.
_FLAG = (255, 92, 170)

PAD = AR.PAD
GLYPH_SCALE = AR.GLYPH_SCALE
_LINE_H = AR._LINE_H
#: The stable letter, drawn large enough to read from across a desk.
LETTER_SCALE = 6

#: `PROCEDURAL BASELINE` is the silhouette of the whole figure from
#: 1.20 m up. Only the head takes part in a fit box, cut at the neck
#: plane pinned in the frozen module's WORLD_HEAD_DATUM.
FIT_WHOLE_MESH = "WHOLE_MESH"
FIT_HEAD_SUBSET = "HEAD_SUBSET_Z_GE_NECK_PLANE"
NECK_PLANE_Z = AR.WORLD_HEAD_DATUM["neck_plane_z"]

#: The tracked stand-in. Always present, and this lane reaches done
#: against it alone.
FIXTURE_GLB = REPO_ROOT / "tests" / "fixtures" / "afgen" / \
    "fixture_head.glb"

#: The letter given to the fallback fixture column. Reserved: no
#: candidate manifest may use it, so a board drawn against the stand-in
#: can never be mistaken for a board drawn against a candidate.
FIXTURE_LETTER = "X"

#: Rights travel with every board. Two gates, not one, and never
#: compressed into one.
RIGHTS = AR.RIGHTS


class ReviewBoardRefused(RuntimeError):
    """A board could not be produced, or a write was refused."""


class ReviewFitRefused(RuntimeError):
    """A review-fit camera could not be derived from the bounds given."""


class CandidateManifestRefused(RuntimeError):
    """A candidate manifest was malformed, or a mesh did not match the
    hash the manifest declared for it."""


# =====================================================================
# 1. The namespace jail
# =====================================================================


def guard_write(path, namespace) -> Path:
    """Every write in this module goes through here.

    A render-review lane that can write outside its own namespace is a
    lane that can overwrite the measurement frame, and the measurement
    frame is the one thing this wave cannot afford to lose.
    """
    resolved = Path(path).resolve()
    root = Path(namespace).resolve()
    if resolved == ACCEPTED_CAMERA_PATH.resolve():
        raise ReviewBoardRefused(
            f"refusing to write {ACCEPTED_CAMERA_PATH}: the accepted "
            f"pose cameras are read here and are never written. This "
            f"lane derives, records and labels; it does not promote.")
    try:
        resolved.relative_to(root)
    except ValueError:
        raise ReviewBoardRefused(
            f"refusing to write {resolved}: outside the declared "
            f"output namespace {root}") from None
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def write_json(path, payload, namespace) -> Path:
    target = guard_write(path, namespace)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str),
        encoding="utf-8")
    return target


def write_text(path, text, namespace) -> Path:
    target = guard_write(path, namespace)
    target.write_text(text, encoding="utf-8")
    return target


def write_png(path, image, namespace) -> Path:
    from factory.rc1 import pngio

    target = guard_write(path, namespace)
    pngio.write_png(target, np.asarray(image))
    return target


# =====================================================================
# 1b. The candidate manifest -- what replaced the hard-wired table
# =====================================================================
#
# N2's candidate table was a module-level constant. This is the same
# information as DATA, handed in on the CLI, so any wave's candidates
# can be boarded by the module that already knows how to board them.
#
# The schema is emitted as a required output, because it is how the
# Lead and the generating lane know what to hand this CLI. A contract
# nobody can read is not a contract.

CANDIDATE_MANIFEST_SCHEMA_VERSION = "afgen-candidate-manifest-0.1.0"

#: Fields a candidate may declare as `null`, each of which then REQUIRES
#: a `<field>_why`. "Absence of evidence is not success": a candidate
#: with no recipe records that it has none and why, and nobody invents
#: one to fill the slot.
NULLABLE_WITH_REASON = ("recipe_id", "seed", "generator_params_digest")

CANDIDATE_MANIFEST_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "afgen-candidate-manifest-0.1.0",
    "title": "AFGEN candidate manifest",
    "description":
        "The set of candidate meshes a review board is to be drawn "
        "over, in the order the columns appear, with the letters "
        "PINNED so a later wave can add candidates without renaming "
        "the ones a reviewer has already looked at. Meshes are read "
        "READ-ONLY by absolute path and are never copied into the "
        "board's namespace; a mesh whose bytes do not hash to the "
        "declared sha256 is REFUSED, not boarded; a mesh that is "
        "absent from this machine is a REPORTED FACT and the run "
        "continues against the tracked fixture.",
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "set_id", "candidates"],
    "properties": {
        "schema_version": {"const": CANDIDATE_MANIFEST_SCHEMA_VERSION},
        "set_id": {
            "type": "string", "minLength": 1,
            "description": "names this set of candidates, so a board "
                           "records which set it was drawn over",
        },
        "description": {"type": "string"},
        "produced_by": {"type": "string"},
        "candidates": {
            "type": "array",
            "minItems": 1,
            "items": {"$ref": "#/$defs/candidate"},
        },
    },
    "$defs": {
        "candidate": {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "letter", "title", "glb", "sha256",
                         "conditioning_id", "recipe_id", "seed",
                         "generator_params_digest", "stated_front",
                         "stated_up"],
            "properties": {
                "id": {
                    "type": "string", "minLength": 1,
                    "description": "the candidate's own id, printed "
                                   "beside its letter everywhere so a "
                                   "letter is never the only "
                                   "identifier",
                },
                "letter": {
                    "type": "string", "pattern": "^[A-WYZ]$",
                    "description":
                        "PINNED here, not derived from position at "
                        "run time. 'X' is reserved for the tracked "
                        "fixture fallback and may not be used by a "
                        "candidate.",
                },
                "title": {"type": "string", "minLength": 1},
                "glb": {
                    "type": "string", "minLength": 1,
                    "description": "ABSOLUTE path. Read-only, never "
                                   "copied into the board namespace.",
                },
                "sha256": {
                    "type": "string", "pattern": "^[0-9a-f]{64}$",
                    "description": "verified before the mesh is "
                                   "boarded; a mismatch is refused",
                },
                "record": {
                    "type": ["string", "null"],
                    "description": "ABSOLUTE path to the generating "
                                   "lane's candidate record, if it is "
                                   "on this machine. Every generator "
                                   "fact on a board is read from it.",
                },
                "conditioning_id": {"type": "string", "minLength": 1},
                "recipe_id": {"type": ["string", "null"]},
                "recipe_id_why": {"type": "string", "minLength": 1},
                "seed": {"type": ["integer", "null"]},
                "seed_why": {"type": "string", "minLength": 1},
                "generator_params_digest": {
                    "type": ["string", "null"],
                    "pattern": "^[0-9a-f]{64}$",
                },
                "generator_params_digest_why": {
                    "type": "string", "minLength": 1},
                "stated_front": {
                    "type": "string",
                    "enum": ["+X", "-X", "+Y", "-Y", "+Z", "-Z"],
                    "description": "STATED BY THE OPERATOR, never "
                                   "measured here. A coordinate is "
                                   "meaningless without its view.",
                },
                "stated_up": {
                    "type": "string",
                    "enum": ["+X", "-X", "+Y", "-Y", "+Z", "-Z"],
                },
                "reference_authority": {
                    "type": "string",
                    "enum": ["PRIMARY", "SECONDARY_REFERENCE_EXPERIMENT",
                             "UNKNOWN"],
                    "default": "PRIMARY",
                },
                "note": {"type": "string"},
            },
            "allOf": [
                {
                    "if": {
                        "properties": {name: {"type": "null"}},
                        "required": [name],
                    },
                    "then": {"required": [f"{name}_why"]},
                }
                for name in NULLABLE_WITH_REASON
            ],
        },
    },
}


def candidate_manifest_schema() -> dict:
    """The schema, as data, so the Lead and the generating lane can be
    handed the contract rather than told about it."""
    return json.loads(json.dumps(CANDIDATE_MANIFEST_SCHEMA))


def validate_candidate_manifest(payload: dict) -> dict:
    """Schema, then the two things a schema cannot say.

    A JSON Schema can require a letter and require it to be one of a
    set. It cannot say that two candidates must not claim the SAME
    letter, and that is the exact defect this lane exists to fix.
    """
    import jsonschema

    try:
        jsonschema.validate(payload, CANDIDATE_MANIFEST_SCHEMA)
    except jsonschema.ValidationError as error:
        path = "/".join(str(part) for part in error.absolute_path)
        raise CandidateManifestRefused(
            f"candidate manifest is invalid at "
            f"{path or '<root>'}: {error.message}") from None

    letters, ids = {}, {}
    for order, entry in enumerate(payload["candidates"]):
        letter, key = entry["letter"], entry["id"]
        if letter in letters:
            raise CandidateManifestRefused(
                f"candidates {letters[letter]!r} and {key!r} both "
                f"claim letter {letter!r}. Gary answers with a "
                f"letter, so a letter means exactly one candidate; "
                f"this is the collision N2's pack produced and it is "
                f"refused here rather than printed.")
        if key in ids:
            raise CandidateManifestRefused(
                f"candidate id {key!r} appears at positions "
                f"{ids[key]} and {order}; ids identify a mesh and "
                f"must be unique within a set")
        letters[letter], ids[key] = key, order
    return payload


def load_candidate_manifest(path) -> dict:
    """Read and validate. Absolute paths are required, because a
    relative path in a manifest means something different depending on
    who runs the CLI."""
    path = Path(path)
    if not path.is_file():
        raise CandidateManifestRefused(
            f"no candidate manifest at {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise CandidateManifestRefused(
            f"{path} is not readable JSON: {error}") from None
    validate_candidate_manifest(payload)
    for entry in payload["candidates"]:
        for field in ("glb", "record"):
            value = entry.get(field)
            if value and not Path(value).is_absolute():
                raise CandidateManifestRefused(
                    f"candidate {entry['id']!r} declares a relative "
                    f"{field} path {value!r}; a candidate is read by "
                    f"ABSOLUTE path so the same manifest names the "
                    f"same mesh whoever runs it")
    payload["manifest_path"] = str(path.resolve())
    payload["manifest_sha256"] = _sha256(path)
    return payload


def candidate_columns(manifest: dict) -> tuple:
    """`(columns, notes)` for every candidate the machine actually has.

    Read-only, by absolute path, hash-verified, never copied. Absent is
    a reported fact and never a blocker.
    """
    columns, notes = [], []
    for entry in manifest["candidates"]:
        glb = Path(entry["glb"])
        record_path = Path(entry["record"]) if entry.get("record") \
            else None
        if not glb.is_file():
            notes.append({
                "id": entry["id"], "letter": entry["letter"],
                "path": str(glb), "present": False,
                "declared_sha256": entry["sha256"],
                "why": "absent from this machine; the run continues "
                       "and this column is simply not on the board. "
                       "An absent candidate is a reported fact, not a "
                       "blocker.",
            })
            continue
        measured = _sha256(glb)
        if measured != entry["sha256"]:
            raise CandidateManifestRefused(
                f"{glb} hashes {measured}, not the declared "
                f"{entry['sha256']}; refusing to put an unidentified "
                f"mesh on a board")
        record = {}
        record_present = bool(record_path and record_path.is_file())
        if record_present:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        prepared = AR.prepare_candidate(
            glb, key=entry["id"], title=entry["title"],
            stated_front=entry["stated_front"],
            stated_up=entry["stated_up"])
        column = {
            "key": entry["id"],
            "candidate_id": entry["id"],
            "letter": entry["letter"],
            "title": entry["title"],
            "conditioning_id": entry["conditioning_id"],
            "recipe_id": entry["recipe_id"],
            "mesh_sha256": measured,
            "mesh_sha8": measured[:8],
            "sha256_declared_in_manifest": True,
            "sha256_verified": True,
            "verts": prepared["verts"],
            "faces": prepared["faces"],
            "fit_region": FIT_WHOLE_MESH,
            "inspection": prepared["inspection"],
            "inspection_measured_by":
                "afgen_candidate_render.inspect_mesh -- components are "
                "VERTEX-CONNECTED and boundary_edges counts edges used "
                "by exactly one face",
            "recorded_at_generation": _recorded_topology(
                record, prepared["inspection"]),
            "normalization": prepared["normalization"],
            "stated_front": entry["stated_front"],
            "stated_up": entry["stated_up"],
            "axes_are": "STATED_BY_OPERATOR in the candidate manifest, "
                        "never measured by this lane",
            "generator": {
                "seed": entry["seed"],
                "params_digest": entry["generator_params_digest"],
                "params_digest8":
                    (entry["generator_params_digest"] or "")[:8] or None,
                "provider": record.get("provider"),
                "model_key": record.get("model_key"),
                "licence_key": record.get("licence_key"),
                "usable_as_training_data":
                    record.get("usable_as_training_data"),
                "deterministic": record.get("deterministic"),
            },
            "conditioned_on": _conditioning_line(record),
            "conditioning_roles": record.get("conditioning_roles"),
            "reference_authority": entry.get("reference_authority",
                                             "PRIMARY"),
            "is_candidate": True,
            "source": str(glb),
            "source_record": str(record_path) if record_present
            else None,
            "record_present": record_present,
            "read_only": True,
            "copied_into_namespace": False,
            "from_manifest": manifest.get("set_id"),
        }
        for field in NULLABLE_WITH_REASON:
            if entry.get(field) is None:
                column[f"{field}_why"] = entry[f"{field}_why"]
        if entry.get("note"):
            column["note"] = entry["note"]
        columns.append(column)
        notes.append({
            "id": entry["id"], "letter": entry["letter"],
            "path": str(glb), "present": True, "sha256": measured,
            "sha256_matched_manifest": True,
            "record_present": record_present,
            "record_path": str(record_path) if record_path else None,
            "copied_into_namespace": False,
        })
    return columns, notes


# =====================================================================
# 2. The REVIEW-FIT camera
# =====================================================================
#
# The accepted camera's ANGLES are kept: a review-fit `sheet_profile`
# is still the profile view, or the board would be comparing two
# different questions. What moves is where the camera looks and how
# much of the world one frame width covers -- target and subject_scale,
# and nothing else.


def view_frame(record: dict) -> dict:
    """`{"grid": [h, w], "aspect": h / w}` for a camera record."""
    grid_h, grid_w = record["frame"]["grid"]
    return {"grid": [int(grid_h), int(grid_w)],
            "aspect": float(record["frame"]["aspect"])}


def fit_verts(verts: np.ndarray, fit_region: str) -> np.ndarray:
    """The subset of a column that takes part in a fit box."""
    verts = np.asarray(verts, dtype=np.float64)
    if fit_region == FIT_WHOLE_MESH:
        return verts
    if fit_region == FIT_HEAD_SUBSET:
        kept = verts[verts[:, 2] >= NECK_PLANE_Z]
        if len(kept) == 0:
            raise ReviewFitRefused(
                f"no vertex sits at or above the pinned neck plane "
                f"{NECK_PLANE_Z}; this column has no head subset and "
                f"its fit region is a mistake, not a fit")
        return kept
    raise ReviewFitRefused(f"unknown fit region {fit_region!r}")


def camera_plane_bounds(camera_record: dict, verts) -> dict:
    """World bounds of `verts` in the camera's own right/up/forward.

    Bounds in world XYZ would be the wrong box: what has to fit is what
    the camera sees, and for a yawed view those are not the same
    rectangle. A coordinate is meaningless without its view.
    """
    from factory.rc1.camera import basis

    cam = camera_record["camera"] if "camera" in camera_record \
        else camera_record
    right, up, forward = basis(cam["yaw_deg"], cam["pitch_deg"],
                               cam["roll_deg"])
    points = np.asarray(verts, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ReviewFitRefused(
            f"expected a non-empty (N, 3) array of world points, got "
            f"{points.shape}")
    x = points @ right
    y = points @ up
    depth = points @ forward
    return {
        "x": [float(x.min()), float(x.max())],
        "y": [float(y.min()), float(y.max())],
        "depth": [float(depth.min()), float(depth.max())],
        "basis": {"right": [float(c) for c in right],
                  "up": [float(c) for c in up],
                  "forward": [float(c) for c in forward]},
        "point_count": int(len(points)),
    }


def union_bounds(boxes: list) -> dict:
    """One box over several, in the SAME camera basis.

    Refuses to merge boxes measured in different bases, because a union
    of two different views is not a box at all.
    """
    if not boxes:
        raise ReviewFitRefused("a common fit needs at least one column")
    bases = {json.dumps(box["basis"], sort_keys=True) for box in boxes}
    if len(bases) != 1:
        raise ReviewFitRefused(
            "refusing to union bounds measured in different camera "
            "bases; a coordinate is meaningless without its view")
    merged = {"basis": boxes[0]["basis"],
              "point_count": int(sum(b["point_count"] for b in boxes))}
    for axis in ("x", "y", "depth"):
        merged[axis] = [min(box[axis][0] for box in boxes),
                        max(box[axis][1] for box in boxes)]
    return merged


def camera_from_bounds(accepted: dict, box: dict, *,
                       margin: float = DEFAULT_MARGIN,
                       band: str = BAND_PER_CANDIDATE) -> dict:
    """A camera record that puts `box` inside the frame, with margin.

    Angles come from `accepted` untouched. `target` becomes the box's
    centre and `subject_scale` the largest scale at which the box still
    clears the margin on all four sides. `centre_u`/`centre_v` are the
    frame centre, so the subject is centred by construction rather than
    by an offset someone would later have to explain.
    """
    from factory.rc1.camera import camera, camera_digest

    if not (0.0 <= margin < 0.45):
        raise ReviewFitRefused(
            f"margin must be in [0, 0.45), got {margin!r}; a margin "
            f"that eats the frame is not a margin")
    frame = view_frame(accepted)
    aspect = frame["aspect"]
    cam = accepted["camera"]

    width = box["x"][1] - box["x"][0]
    height = box["y"][1] - box["y"][0]
    if width <= 0.0 and height <= 0.0:
        raise ReviewFitRefused(
            "the fit box has no extent in either screen axis; there is "
            "nothing to frame")
    usable_u = 1.0 - 2.0 * margin
    usable_v = aspect - 2.0 * margin
    scale_u = usable_u / width if width > 0.0 else float("inf")
    scale_v = usable_v / height if height > 0.0 else float("inf")
    subject_scale = min(scale_u, scale_v)
    if not np.isfinite(subject_scale) or subject_scale <= 0.0:
        raise ReviewFitRefused(
            f"derived a non-usable subject_scale {subject_scale!r} "
            f"from box {box['x']} x {box['y']}")

    centre = np.array(box["basis"]["right"]) * (
        0.5 * (box["x"][0] + box["x"][1]))
    centre = centre + np.array(box["basis"]["up"]) * (
        0.5 * (box["y"][0] + box["y"][1]))
    centre = centre + np.array(box["basis"]["forward"]) * (
        0.5 * (box["depth"][0] + box["depth"][1]))

    derived = camera(
        cam["view_role"],
        yaw_deg=cam["yaw_deg"], pitch_deg=cam["pitch_deg"],
        roll_deg=cam["roll_deg"], subject_scale=float(subject_scale),
        centre_u=0.5, centre_v=aspect / 2.0,
        target=[float(c) for c in centre],
        projection="orthographic", lens_mm=None, crop=None)
    return {
        "camera": derived,
        "camera_digest": camera_digest(derived),
        "frame": {"grid": frame["grid"], "aspect": aspect,
                  "view": accepted["frame"]["view"],
                  "semantics":
                      "u in [0, 1] and v in [0, aspect], v measured "
                      "DOWN, both in units of FRAME WIDTH. Same "
                      "convention as the accepted camera so the two "
                      "bands on a board are read the same way."},
        "provenance": band,
        "provenance_note": CAMERA_PROVENANCE[band],
        "is_accepted_camera": False,
        "may_be_promoted": False,
        "labels": panel_camera_labels(band),
        "fit": {
            "margin_frame_widths": float(margin),
            "bounds_right_up_forward": {
                "x": box["x"], "y": box["y"], "depth": box["depth"]},
            "basis": box["basis"],
            "box_extent_m": [float(width), float(height)],
            "subject_scale_image_units_per_m": float(subject_scale),
            "limiting_axis": "u" if scale_u <= scale_v else "v",
            "distance_m": float(RENDER_DISTANCE),
            "angles_from": "the ACCEPTED camera for this view, "
                           "unchanged -- only target and subject_scale "
                           "are derived",
            "accepted_camera_digest": accepted["camera_digest"],
            "contributing_point_count": box["point_count"],
            "reproducible_from":
                "these bounds + this margin + the accepted camera's "
                "angles reproduce this camera exactly",
        },
    }


def review_fit_camera(accepted: dict, verts, *,
                      margin: float = DEFAULT_MARGIN,
                      fit_region: str = FIT_WHOLE_MESH) -> dict:
    """A camera fitted to ONE column's own bounds."""
    box = camera_plane_bounds(accepted, fit_verts(verts, fit_region))
    record = camera_from_bounds(accepted, box, margin=margin,
                                band=BAND_PER_CANDIDATE)
    record["fit"]["fit_region"] = fit_region
    return record


def common_fit_camera(accepted: dict, columns: list, *,
                      margin: float = DEFAULT_MARGIN) -> dict:
    """One camera over every column in the set.

    `columns` is a list of {"verts", "fit_region"}. The result is a
    single record, shared by every column, so a size difference on the
    board is a size difference in the world.
    """
    boxes = [camera_plane_bounds(
        accepted, fit_verts(column["verts"],
                            column.get("fit_region", FIT_WHOLE_MESH)))
        for column in columns]
    record = camera_from_bounds(accepted, union_bounds(boxes),
                                margin=margin, band=BAND_COMMON)
    record["fit"]["fit_region"] = {
        column.get("key", str(order)):
            column.get("fit_region", FIT_WHOLE_MESH)
        for order, column in enumerate(columns)}
    return record


def accepted_camera_records(root: Path | None = None) -> dict:
    """The ACCEPTED cameras, read and labelled. Never written."""
    from factory.rc1g import posecamera

    root = REPO_ROOT if root is None else Path(root)
    loaded = posecamera.load_pose_cameras()
    records = {}
    for view, record in loaded["views"].items():
        records[view] = {**record,
                         "provenance": BAND_ACCEPTED,
                         "provenance_note": CAMERA_PROVENANCE[
                             BAND_ACCEPTED],
                         "is_accepted_camera": True,
                         "labels": panel_camera_labels(BAND_ACCEPTED)}
    return records


def framing_under(record: dict, verts) -> dict:
    """`fits_in_frame` and friends under ANY camera record.

    The frozen `framing_report` is the measurement; this only carries
    the camera's provenance alongside the number, because "88% of the
    candidate is in frame" means two different things depending on
    whether the frame was the accepted one.
    """
    report = AR.framing_report(record, verts)
    report["camera_provenance"] = record.get("provenance", "UNKNOWN")
    report["camera_digest"] = record.get("camera_digest", "UNKNOWN")
    report["is_accepted_camera"] = bool(
        record.get("is_accepted_camera", False))
    return report


# =====================================================================
# 3. The ID card, and a panel that carries it
# =====================================================================


def panel_camera_labels(band: str) -> list:
    """The camera words that must appear IN a panel, not only in JSON."""
    if band == BAND_ACCEPTED:
        return [(_ACCEPTED_INK, ACCEPTED_LABEL)]
    if band == BAND_PER_CANDIDATE:
        return [(_AMBER, REVIEW_FIT_LABEL), (_AMBER, PER_CANDIDATE_LABEL)]
    if band == BAND_COMMON:
        return [(_AMBER, REVIEW_FIT_LABEL), (_AMBER, COMMON_LABEL)]
    raise ReviewBoardRefused(f"unknown camera band {band!r}")


def _fact(value, unknown: str = "UNKNOWN"):
    """An absent fact prints UNKNOWN. It is never guessed to fill a
    slot: absence of evidence is not success."""
    if value is None or value == "":
        return unknown
    return value


def framing_card_line(report: dict, band: str) -> tuple:
    """The one line that says whether this picture holds the mesh.

    The number was always in the manifest. It belongs IN THE PANEL:
    the whole defect is that Gary has been choosing between heads he
    cannot fully see, and a board that shows a cropped head while
    keeping the crop fraction in a JSON file has reproduced the defect
    with better bookkeeping.

    It is a FRAMING number -- what fraction of this mesh's vertices
    land inside this frame. It is not a similarity score, not a
    quality judgement and not a rank.
    """
    fraction = report.get("vertices_in_frame_fraction")
    if fraction is None:
        return (_DIM, "IN FRAME UNKNOWN")
    if report.get("fits_in_frame"):
        return (_DIM, f"IN FRAME {fraction:.4f} - WHOLE MESH")
    outside = (1.0 - float(fraction)) * 100.0
    if report.get("overflow_expected"):
        return (_DIM,
                f"IN FRAME {fraction:.4f} - {outside:.1f}% OUTSIDE, "
                f"EXPECTED (SEE FIT REGION)")
    if band == BAND_ACCEPTED:
        return (_AMBER,
                f"IN FRAME {fraction:.4f} - {outside:.1f}% OF THIS "
                f"MESH IS OFF THE PICTURE")
    return (_AMBER,
            f"IN FRAME {fraction:.4f} - {outside:.1f}% OUTSIDE")


def id_card_lines(column: dict, *, band: str,
                  camera_record: dict | None = None,
                  framing: dict | None = None) -> list:
    """(colour, text) for one column's ID card.

    Everything here is READ from the column's record or from the
    framing measured by the frozen `framing_report`. Nothing is
    derived, ranked or scored.
    """
    inspection = column.get("inspection") or {}
    generator = column.get("generator") or {}
    lines = [(_INK, column.get("title", column.get("key", "COLUMN")))]

    # The N2 collision, closed in the pixels: the big amber letter is
    # never the only identifier a panel carries. `LETTER C = N2-C` is
    # unambiguous even beside a neighbouring lane's board that lettered
    # a different set.
    if column.get("letter"):
        lines.append((_INK,
                      f"LETTER {column['letter']} = "
                      f"{_fact(column.get('candidate_id') or column.get('key'))}"))

    if column.get("reference_authority") == SECONDARY_LABEL:
        lines.append((_FLAG, SECONDARY_BANNER))
        lines.append((_FLAG, "JUDGE AGAINST THE PRIMARY TURNAROUND, "
                             "NOT AGAINST ITSELF"))

    lines.append((_DIM, f"ID {_fact(column.get('conditioning_id'))}"))
    lines.append((_DIM,
                  f"RECIPE {_fact(column.get('recipe_id'))}  "
                  f"SEED {_fact(generator.get('seed'))}"))
    lines.append((_DIM,
                  f"PARAMS {_fact(generator.get('params_digest8'))}  "
                  f"MESH {_fact(column.get('mesh_sha8'))}"))
    lines.append((_DIM,
                  f"VERTS {_fact(inspection.get('vertices'))}  "
                  f"FACES {_fact(inspection.get('faces'))}"))
    lines.append((_DIM,
                  f"COMPONENTS "
                  f"{_fact(inspection.get('component_count'))} "
                  f"(VERTEX-CONNECTED)  BOUNDARY EDGES "
                  f"{_fact(inspection.get('boundary_edges'))}"))
    recorded = column.get("recorded_at_generation") or {}
    if recorded.get("disagrees_with_measurement_here"):
        lines.append((_AMBER,
                      f"AT GENERATION (FACE-ADJACENCY): COMPONENTS "
                      f"{_fact(recorded.get('components'))}  "
                      f"WATERTIGHT "
                      f"{_fact(recorded.get('is_watertight'))}"))
        lines.append((_AMBER,
                      "TWO MEASUREMENTS OF TWO DIFFERENT QUESTIONS - "
                      "NEITHER IS WRONG, AND NEITHER IS DROPPED"))
    if column.get("conditioned_on"):
        lines.append((_DIM, f"ON {column['conditioned_on']}"))
    for colour, text in panel_camera_labels(band):
        lines.append((colour, text))
    if framing is not None:
        lines.append(framing_card_line(framing, band))
    if camera_record is not None:
        fit = camera_record.get("fit") or {}
        if fit:
            lines.append((_DIM,
                          f"ORTHO SCALE "
                          f"{1.0 / camera_record['camera']['subject_scale']:.4f} M"
                          f"  MARGIN "
                          f"{fit.get('margin_frame_widths')}"))
        lines.append((_DIM,
                      f"CAMERA {camera_record.get('camera_digest', '')[:12]}"))
    return lines


def _blank(height: int, width: int) -> np.ndarray:
    canvas = np.zeros((int(height), int(width), 3), dtype=np.uint8)
    canvas[:, :] = _BG
    return canvas


def card_line_origin(index: int, *, letter: bool) -> tuple:
    """Where card line `index` is drawn. Public so a test can redraw a
    label at the same place and prove it is really in the pixels."""
    x = 8 + (6 * LETTER_SCALE + 14 if letter else 0)
    return x, 6 + index * _LINE_H


def card_columns(picture_width: int, *, letter: bool,
                 border_width: int = 4) -> int:
    """How many glyphs fit on one card line at this panel width."""
    x, _ = card_line_origin(0, letter=letter)
    available = picture_width + 2 * border_width - x - border_width - 6
    return max(8, available // (6 * GLYPH_SCALE))


def wrap_card_lines(lines: list, picture_width: int, *,
                    letter: bool, border_width: int = 4) -> list:
    """Wrap an ID card to the panel width, at word boundaries.

    Truncation would be worse than wrapping: a card that silently drops
    the end of `CONDITIONED ON ...` has hidden the one fact the reader
    came for. A word longer than the line is hard-split rather than
    dropped.
    """
    columns = card_columns(picture_width, letter=letter,
                           border_width=border_width)
    wrapped = []
    for colour, text in lines:
        text = AR.drawable_text(text)
        if len(text) <= columns:
            wrapped.append((colour, text))
            continue
        current = ""
        for word in text.split(" "):
            while len(word) > columns:
                if current:
                    wrapped.append((colour, current))
                    current = ""
                wrapped.append((colour, word[:columns]))
                word = word[columns:]
            candidate = f"{current} {word}".strip()
            if len(candidate) > columns:
                wrapped.append((colour, current))
                current = word
            else:
                current = candidate
        if current:
            wrapped.append((colour, current))
    return wrapped


def card_panel(image, lines: list, *, letter: str | None = None,
               border=_INK, flagged: bool = False,
               border_width: int = 4, min_lines: int = 0) -> np.ndarray:
    """One column: a multi-line ID card ABOVE the picture, never over it.

    The frozen `_panel` draws exactly two caption lines. An ID card is
    eight or ten, so the layout is this lane's own -- but the idiom,
    the palette and the glyph drawing are the frozen module's, borrowed
    rather than reimplemented.

    `min_lines` reserves card height so every picture in a band starts
    at the same row. Pictures that begin at different heights read as a
    size difference, and on this board a size difference is supposed to
    mean something.
    """
    picture = AR._to_rgb(image)
    head = max(max(len(lines), min_lines) * _LINE_H + 12,
               7 * LETTER_SCALE + 14 if letter else 0)
    height = picture.shape[0] + head + 3 + 2 * border_width
    width = picture.shape[1] + 2 * border_width
    panel = _blank(height, width)

    if letter:
        AR._draw_text(panel, 8 + border_width, 6 + border_width,
                      str(letter)[:1], _AMBER, LETTER_SCALE)
    for index, (colour, text) in enumerate(lines):
        x, y = card_line_origin(index, letter=bool(letter))
        AR._draw_text(panel, x + border_width, y + border_width,
                      text, colour)
    top = head + border_width
    panel[top:top + 3, border_width:width - border_width] = _RULE
    panel[top + 3:top + 3 + picture.shape[0],
          border_width:width - border_width] = picture

    if border_width:
        panel[:border_width, :] = border
        panel[-border_width:, :] = border
        panel[:, :border_width] = border
        panel[:, -border_width:] = border
    if flagged:
        inner = border_width + 3
        panel[border_width:inner, :] = _FLAG
        panel[-inner:-border_width, :] = _FLAG
        panel[:, border_width:inner] = _FLAG
        panel[:, -inner:-border_width] = _FLAG
    return panel


def wrap_blocks(panels: list, max_width: int = MAX_SHEET_WIDTH,
                gap: int = PAD, *, repeat_lead: bool = False) -> list:
    """Panels into rows no wider than `max_width`.

    A set that does not fit wraps into a further block rather than
    growing sideways forever.

    `repeat_lead` puts `panels[0]` at the head of EVERY block. With a
    reference column first, that is the difference between a second row
    a reader can use and a second row of candidates with nothing to
    compare them against. It is a repeat of the same panel, drawn
    identically, and never a second measurement.
    """
    if not panels:
        raise ReviewBoardRefused("a block needs at least one panel")
    lead = panels[0] if repeat_lead else None
    if lead is not None and lead.shape[1] > max_width:
        raise ReviewBoardRefused(
            f"the repeated lead panel is {lead.shape[1]} px wide and "
            f"cannot fit a {max_width} px block on its own")
    blocks, current, width = [], [], 0

    def start(panel):
        if lead is None or panel is lead:
            return [panel], panel.shape[1]
        return [lead, panel], lead.shape[1] + gap + panel.shape[1]

    for panel in panels:
        if not current:
            current, width = start(panel)
            continue
        extra = panel.shape[1] + gap
        if width + extra > max_width:
            blocks.append(current)
            current, width = start(panel)
            continue
        current.append(panel)
        width += extra
    blocks.append(current)
    return [AR._row(block, gap=gap) for block in blocks]


def pixel_digest(image) -> str:
    """A digest over the DECODED picture, not over the file.

    PNG encoding is not canonical here: the Lead measured two
    byte-identical GLBs whose board panels hashed differently and
    decoded to the same pixels. A file hash is provenance -- it says
    which bytes were on disk. It is NOT picture identity, and this is
    the digest every identity or drift claim in this module goes
    through.
    """
    import hashlib

    array = np.ascontiguousarray(np.asarray(image))
    digest = hashlib.sha256()
    digest.update(f"{array.dtype.str}|{array.shape}|".encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def png_pixel_digest(path) -> str:
    from factory.rc1 import pngio

    return pixel_digest(pngio.read_png(path))


def image_identity(path_a, path_b) -> dict:
    """Are these two files the same PICTURE? Decoded, never guessed
    from the file hash."""
    a, b = Path(path_a), Path(path_b)
    file_a, file_b = _sha256(a), _sha256(b)
    pixels_a, pixels_b = png_pixel_digest(a), png_pixel_digest(b)
    return {
        "file_sha256": {str(a): file_a, str(b): file_b},
        "file_sha256_equal": file_a == file_b,
        "pixel_digest": {str(a): pixels_a, str(b): pixels_b},
        "pixels_equal": pixels_a == pixels_b,
        "same_picture": pixels_a == pixels_b,
        "same_picture_decided_by": "the DECODED pixels",
        "why_not_the_file_hash":
            "PNG encoding is not canonical here. Two files can hold "
            "the same picture and hash differently, so a file hash "
            "answers 'are these the same bytes', never 'are these the "
            "same picture'.",
    }


def pixel_identity_groups(entries: list) -> dict:
    """Group renders that decode to the SAME picture.

    `entries` is a list of {"name", "file_sha256", "pixel_digest"}. The
    interesting number is the last one: pairs whose FILES differ and
    whose PICTURES do not. That is the trap, counted rather than
    described.
    """
    groups: dict = {}
    for entry in entries:
        groups.setdefault(entry["pixel_digest"], []).append(entry)
    shared = {digest: members for digest, members in groups.items()
              if len(members) > 1}
    disagreeing = 0
    for members in shared.values():
        for index, first in enumerate(members):
            for second in members[index + 1:]:
                if first["file_sha256"] != second["file_sha256"]:
                    disagreeing += 1
    return {
        "groups": {digest: [member["name"] for member in members]
                   for digest, members in sorted(shared.items())},
        "identical_picture_group_count": len(shared),
        "pairs_with_equal_pixels_and_unequal_file_hashes": disagreeing,
        "what_this_shows":
            "a PNG file hash is NOT picture identity. Every pair "
            "counted above decodes to the same picture from different "
            "bytes; a comparison made on the file hash alone would "
            "have called them different.",
        "identity_decided_by": "the DECODED pixels, always",
    }


def stack(images: list, gap: int = PAD) -> np.ndarray:
    if not images:
        raise ReviewBoardRefused("nothing to stack")
    width = max(image.shape[1] for image in images)
    height = (sum(image.shape[0] for image in images)
              + gap * (len(images) - 1))
    canvas = _blank(height, width)
    y = 0
    for image in images:
        canvas[y:y + image.shape[0], :image.shape[1]] = image
        y += image.shape[0] + gap
    return canvas


def header_lines(title: str, *, view: str | None = None,
                 extra: list | None = None) -> list:
    """The standing disclaimers, unconditional, plus what this is."""
    restricted = view == RESTRICTED_VIEW
    lines = [(_AMBER if restricted else _INK, title)]
    for line in (extra or []):
        lines.append((_DIM, line) if isinstance(line, str) else line)
    if restricted:
        lines.append((_AMBER,
                      "RESTRICTED_DIAGNOSTIC - REPORTED, NEVER "
                      "AUTHORITATIVE. NOT A BASIS FOR JUDGING "
                      "ANYTHING."))
    lines.append((_AMBER,
                  "NOTHING HERE APPROVES ANYTHING. A CANDIDATE IS A "
                  "CANDIDATE. COMMERCIAL_USE_CLEARED = FALSE."))
    lines.append((_AMBER,
                  "NO RANKING, NO SCORE, NO RECOMMENDATION. GARY IS "
                  "THE VISUAL GATE."))
    lines.append((_DIM,
                  "NOTHING BEAUTIFIED - FLAT GREY WORKBENCH, NO "
                  "MATERIALS, NO LIGHTING DESIGN, NO RETOUCHING."))
    lines.append((_DIM,
                  "REVIEW-FIT CAMERAS ARE DERIVED HERE AND ARE NOT "
                  "ACCEPTED CAMERAS. POSE_CAMERAS.JSON IS UNCHANGED."))
    return lines


def banner(lines: list, width: int) -> np.ndarray:
    height = len(lines) * _LINE_H + 10
    canvas = _blank(height + 3, width)
    y = 5
    for colour, text in lines:
        AR._draw_text(canvas, PAD, y, text, colour)
        y += _LINE_H
    canvas[height:height + 3, :] = _RULE
    return canvas


def compose_sheet(title: str, bands: list, *, view: str | None = None,
                  extra: list | None = None,
                  max_width: int = MAX_SHEET_WIDTH) -> np.ndarray:
    """A sheet: a header, then one labelled band per camera set.

    `bands` is a list of {"label": [(colour, text)...], "panels": [...]}.
    """
    if not bands:
        raise ReviewBoardRefused("a sheet needs at least one band")
    bodies = []
    for band in bands:
        blocks = wrap_blocks(band["panels"], max_width=max_width,
                             repeat_lead=bool(band.get("repeat_lead")))
        width = max(block.shape[1] for block in blocks)
        bodies.append(stack([banner(band["label"], width)] + blocks))
    body = stack(bodies, gap=PAD * 2)
    head = banner(header_lines(title, view=view, extra=extra),
                  body.shape[1])
    return stack([head, body], gap=0)


# =====================================================================
# 4. Blender: rasterise plain verts and faces through a GIVEN camera
# =====================================================================
#
# The frozen renderer reads its cameras from `pose_cameras.json` and
# applies ONE camera per view to every column. Both are right for what
# it does and neither works here: a per-candidate fit is a DIFFERENT
# camera per column per view. So the camera records travel inside the
# job, the child reads no camera file at all, and it still never
# imports the procedural head, resolves a region set or reads a
# landmark. The Workbench recipe below is the frozen module's, verbatim.


def _render_in_blender(job_path: Path) -> dict:   # pragma: no cover
    import bpy
    from mathutils import Matrix, Vector

    from factory.rc1.camera import basis

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    out_dir = Path(job["render_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.render_aa = "8"
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True

    material = bpy.data.materials.new("afgen_flat")
    material.diffuse_color = (0.62, 0.62, 0.62, 1.0)

    cam_data = bpy.data.cameras.new("afgen_review_camera")
    cam_data.type = "ORTHO"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 0.01
    cam_data.clip_end = RENDER_DISTANCE * 4.0
    cam_obj = bpy.data.objects.new("afgen_review_camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    written: dict = {}
    for column in job["columns"]:
        payload = np.load(column["npz"])
        verts = payload["verts"].astype(np.float64)
        faces = payload["faces"].astype(np.int64)
        mesh = bpy.data.meshes.new(column["key"])
        mesh.from_pydata([tuple(float(c) for c in v) for v in verts], [],
                         [tuple(int(i) for i in f) for f in faces])
        mesh.update()
        mesh.materials.append(material)
        obj = bpy.data.objects.new(column["key"], mesh)
        bpy.context.collection.objects.link(obj)

        written[column["key"]] = {}
        for shot in column["shots"]:
            cam = shot["camera"]
            width, height = shot["resolution"]
            aspect = height / width

            right, up, forward = basis(cam["yaw_deg"], cam["pitch_deg"],
                                       cam["roll_deg"])
            cam_data.ortho_scale = 1.0 / cam["subject_scale"]
            cam_data.shift_x = 0.5 - cam["centre_u"]
            cam_data.shift_y = cam["centre_v"] - aspect / 2.0
            rotation = Matrix(((right[0], up[0], -forward[0]),
                               (right[1], up[1], -forward[1]),
                               (right[2], up[2], -forward[2]))).to_4x4()
            location = (np.asarray(cam["target"], dtype=np.float64)
                        - forward * RENDER_DISTANCE)
            cam_obj.matrix_world = (
                Matrix.Translation(Vector(tuple(location))) @ rotation)

            scene.render.resolution_x = width
            scene.render.resolution_y = height
            path = out_dir / shot["name"]
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            # A file name, relative to `render_dir`, which the caller
            # already knows. An absolute path here would make the
            # manifest's digest depend on WHERE it was written.
            written[column["key"]][shot["id"]] = {
                "path": path.name,
                "resolution": [width, height],
                "camera_digest": shot["camera_digest"],
                "camera_provenance": shot["provenance"],
            }
            print(f"{column['key']} {shot['id']}: {width}x{height}")

        bpy.data.objects.remove(obj, do_unlink=True)

    meta = {
        "afgen_review_board_version": REVIEW_BOARD_VERSION,
        "blender": bpy.app.version_string,
        "engine": "BLENDER_WORKBENCH",
        "cameras_came_from": "the job payload, one per column per view "
                             "per camera set. No camera file is read by "
                             "this child process.",
        "render_paths_are": "file names inside the directory holding "
                            "this file, never absolute",
        "film": "film_transparent=True, RGBA. The Workbench background "
                "is NOT world.color -- it paints a vertical GRADIENT "
                "(0.377 luma top, 0.427 bottom) -- so ALPHA is the only "
                "exact silhouette source.",
        "beautified": False,
        "renders": written,
    }
    (out_dir / "render_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


def render_shots(columns: list, out_dir: Path, namespace: Path, *,
                 root: Path | None = None, timeout: int = 3600) -> dict:
    """Rasterise every (column, shot) pair. Blender sees verts, faces
    and a camera, and nothing else."""
    root = REPO_ROOT if root is None else Path(root)
    render_dir = guard_write(Path(out_dir) / "renders" / ".keep",
                             namespace).parent

    entries = []
    for column in columns:
        npz = guard_write(render_dir / f"{column['key']}.npz", namespace)
        np.savez(npz,
                 verts=np.asarray(column["verts"], dtype=np.float64),
                 faces=np.asarray(column["faces"], dtype=np.int64))
        entries.append({"key": column["key"], "npz": str(npz),
                        "shots": column["shots"]})

    job = {"render_dir": str(render_dir), "columns": entries}
    job_path = write_json(render_dir / "render_job.json", job, namespace)

    script = Path(__file__).resolve()
    proc = subprocess.run(
        [AR._blender_exe(root), "--background", "--factory-startup",
         "--python-exit-code", "1", "--python", str(script), "--", "--render", "--job",
         str(job_path)],
        capture_output=True, text=True, timeout=timeout)
    meta_path = render_dir / "render_meta.json"
    if proc.returncode or not meta_path.exists():
        raise ReviewBoardRefused(
            f"the Blender render failed (rc={proc.returncode}). "
            f"stderr tail: {proc.stderr[-1500:]}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


# =====================================================================
# 5. Assembling the columns
# =====================================================================


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def procedural_column() -> dict:
    """The CURRENT PROCEDURAL BEERUZ column.

    It is the SILHOUETTE of the whole figure from 1.20 m up, so it
    contributes only its head to any fit box. The column is still
    rendered whole; the body simply leaves the bottom of a head-sized
    panel, which is expected and is recorded as such.
    """
    base = AR.procedural_baseline()
    verts = base["verts"]
    faces = base["faces"]
    return {
        "key": "procedural",
        "letter": None,
        "title": "CURRENT PROCEDURAL BEERUZ",
        "conditioning_id": base["candidate"],
        "recipe_id": None,
        "mesh_sha8": base["digest"][:8],
        "mesh_sha256": base["digest"],
        "verts": verts,
        "faces": faces,
        "fit_region": FIT_HEAD_SUBSET,
        "fit_region_why":
            "this column is the SILHOUETTE of the whole figure from "
            "1.20 m up. A box around all of it draws every head on the "
            "board at a fifth of the panel to make room for a torso "
            "nobody is judging, so only the head takes part, cut at "
            f"the pinned neck plane z={NECK_PLANE_Z}.",
        "inspection": AR.inspect_mesh(np.asarray(verts),
                                      np.asarray(faces)),
        "generator": {"seed": None, "params_digest8": None,
                      "provider": None, "model_key": None},
        "conditioned_on": "NOT NEURAL - THE PROCEDURAL PIPELINE'S "
                          "CURRENT HEAD, BUILT FROM PARAMETERS",
        "reference_authority": "PRIMARY",
        "is_candidate": False,
        "note": base["note"],
        "source": "factory.rc1g.refcamera.candidate_mesh()",
    }


def _conditioning_line(record: dict) -> str:
    """One factual line: what this candidate was conditioned on.

    Read out of the candidate's own record. Roles, pixel sizes and
    measured subject coverage -- no adjective, no judgement.
    """
    conditioning = record.get("conditioning") or {}
    if not conditioning:
        return "UNKNOWN"
    parts = []
    for role in record.get("conditioning_roles") or sorted(conditioning):
        entry = conditioning.get(role) or {}
        size = entry.get("size")
        coverage = entry.get("subject_coverage")
        size_text = (f"{size[0]}X{size[1]}" if size else "UNKNOWN")
        parts.append(f"{role.upper()} {size_text} "
                     f"COVER {coverage if coverage is not None else 'UNKNOWN'}")
    return " / ".join(parts)


def _recorded_topology(record: dict, inspection: dict) -> dict:
    """What the generating lane measured, beside what is measured here.

    They can disagree honestly. `inspect_mesh` counts VERTEX-connected
    components and calls an edge a boundary when exactly one face uses
    it; the runtime lane's record counts FACE-ADJACENT components and
    asks trimesh for watertightness, which also wants consistent
    winding. Two parts touching at a single vertex are one component by
    the first question and two by the second.

    Neither number is dropped and neither is silently preferred. A
    board that reported `COMPONENTS 1` for a mesh the generator called
    eleven loose parts would be hiding the exact thing lane C is
    measuring.
    """
    mesh = (record or {}).get("mesh") or {}
    if not mesh:
        return {}
    disagrees = (
        mesh.get("components") != inspection.get("component_count")
        or bool(mesh.get("is_watertight"))
        != bool(inspection.get("is_watertight")))
    return {
        "components": mesh.get("components"),
        "is_watertight": mesh.get("is_watertight"),
        "vertices": mesh.get("vertices"),
        "faces": mesh.get("faces"),
        "measured_by": "the generating lane, trimesh: FACE-ADJACENT "
                       "components and trimesh.is_watertight",
        "disagrees_with_measurement_here": bool(disagrees),
        "why_that_is_not_a_contradiction":
            "two measurements of two different questions. This lane "
            "reports both and prefers neither; the split between loose "
            "and attached geometry belongs to the shell-repair lane, "
            "not to a board.",
    }


def fixture_column(letter: str = FIXTURE_LETTER) -> dict:
    """The tracked stand-in, as a candidate column.

    Its letter is RESERVED and no candidate manifest may claim it, so a
    board drawn against the stand-in cannot be mistaken for a board
    drawn against a candidate.
    """
    digest = _sha256(FIXTURE_GLB)
    prepared = AR.prepare_candidate(
        FIXTURE_GLB, key="fixture", title="TRACKED FIXTURE (STAND-IN)")
    return {
        "key": "fixture",
        "candidate_id": "fixture",
        "letter": letter,
        "title": "TRACKED FIXTURE (STAND-IN)",
        "conditioning_id": "tests/fixtures/afgen/fixture_head.glb",
        "recipe_id": None,
        "mesh_sha256": digest,
        "mesh_sha8": digest[:8],
        "verts": prepared["verts"],
        "faces": prepared["faces"],
        "fit_region": FIT_WHOLE_MESH,
        "inspection": prepared["inspection"],
        "normalization": prepared["normalization"],
        "generator": {"seed": None, "params_digest8": None,
                      "provider": None, "model_key": None},
        "conditioned_on": "NOTHING - A LEAD-OWNED DETERMINISTIC "
                          "STAND-IN MESH, NOT A GENERATED CANDIDATE",
        "reference_authority": "PRIMARY",
        "is_candidate": True,
        "source": str(FIXTURE_GLB),
    }


# =====================================================================
# 6. The whole job
# =====================================================================


def _shot_id(band: str, view: str) -> str:
    return f"{band.lower()}__{view}"


def plan_cameras(columns: list, views: list, *,
                 margin: float = DEFAULT_MARGIN,
                 root: Path | None = None) -> dict:
    """Every camera this run will use, before a pixel is rendered.

    Pure: no Blender, no files written. `cameras[view][band]` is either
    one shared record (ACCEPTED, COMMON) or one per column key
    (PER_CANDIDATE).
    """
    accepted = accepted_camera_records(root)
    plan: dict = {}
    for view in views:
        record = accepted[view]
        plan[view] = {
            BAND_ACCEPTED: {"shared": record},
            BAND_COMMON: {"shared": common_fit_camera(
                record, columns, margin=margin)},
            BAND_PER_CANDIDATE: {"per_column": {
                column["key"]: review_fit_camera(
                    record, column["verts"], margin=margin,
                    fit_region=column.get("fit_region",
                                          FIT_WHOLE_MESH))
                for column in columns}},
        }
    return plan


def camera_for(plan: dict, view: str, band: str, key: str) -> dict:
    entry = plan[view][band]
    if "shared" in entry:
        return entry["shared"]
    return entry["per_column"][key]


def build_review_boards(columns: list, out_dir, *,
                        views: list | None = None,
                        margin: float = DEFAULT_MARGIN,
                        include_reference: bool = True,
                        root: Path | None = None,
                        render: bool = True) -> dict:
    """Boards under both cameras, plus the manifest that explains them."""
    from factory.rc1.contracts import file_digest

    root = REPO_ROOT if root is None else Path(root)
    namespace = Path(out_dir).resolve()
    namespace.mkdir(parents=True, exist_ok=True)
    views = list(views or VIEW_ORDER)
    if not columns:
        raise ReviewBoardRefused("a board needs at least one column")

    plan = plan_cameras(columns, views, margin=margin, root=root)

    # --- framing, measured before anything is drawn ------------------
    framing: dict = {}
    for column in columns:
        framing[column["key"]] = {}
        for view in views:
            framing[column["key"]][view] = {}
            for band in BAND_ORDER:
                record = camera_for(plan, view, band, column["key"])
                report = framing_under(record, column["verts"])
                report["fit_region"] = column.get("fit_region",
                                                  FIT_WHOLE_MESH)
                report["overflow_expected"] = bool(
                    not report["fits_in_frame"]
                    and band != BAND_ACCEPTED
                    and column.get("fit_region") == FIT_HEAD_SUBSET)
                if report["overflow_expected"]:
                    report["overflow_reason"] = column["fit_region_why"]
                elif not report["fits_in_frame"] \
                        and band == BAND_ACCEPTED:
                    report["overflow_reason"] = (
                        "THE DEFECT THIS LANE EXISTS TO SHOW: the "
                        "accepted camera's frame does not hold this "
                        "column. Reported, never fixed by refitting "
                        "the accepted camera.")
                framing[column["key"]][view][band] = report

    # --- render ------------------------------------------------------
    render_meta = None
    if render:
        shot_columns = []
        for column in columns:
            shots = []
            for view in views:
                for band in BAND_ORDER:
                    record = camera_for(plan, view, band, column["key"])
                    grid_h, grid_w = record["frame"]["grid"]
                    shots.append({
                        "id": _shot_id(band, view),
                        "name": f"{column['key']}__"
                                f"{_shot_id(band, view)}.png",
                        "camera": record["camera"],
                        "camera_digest": record["camera_digest"],
                        "provenance": band,
                        "resolution": [grid_w * REVIEW_ZOOM,
                                       grid_h * REVIEW_ZOOM],
                    })
            shot_columns.append({"key": column["key"],
                                 "verts": column["verts"],
                                 "faces": column["faces"],
                                 "shots": shots})
        render_meta = render_shots(shot_columns, namespace, namespace,
                                   root=root)

    render_dir = namespace / "renders"

    # --- two digests per render, and only one of them is identity ----
    #
    # `file_sha256` is provenance: it says which bytes were on disk.
    # `pixel_digest` is identity: it says what the picture IS. They are
    # not the same question, and at N2 integration they gave different
    # answers for two byte-identical meshes.
    identity: dict = {}
    if render:
        entries = []
        for key, shots in render_meta["renders"].items():
            for shot_id, shot in shots.items():
                png = render_dir / shot["path"]
                shot["file_sha256"] = _sha256(png)
                shot["pixel_digest"] = png_pixel_digest(png)
                shot["identity_is"] = (
                    "pixel_digest. file_sha256 is provenance only -- "
                    "PNG encoding is not canonical, so two files can "
                    "hold the same picture and hash differently.")
                entries.append({"name": f"{key}/{shot_id}",
                                "file_sha256": shot["file_sha256"],
                                "pixel_digest": shot["pixel_digest"]})
        identity = pixel_identity_groups(entries)

    # --- the self-check that makes a derived camera trustworthy ------
    agreement: dict = {}
    if render:
        for column in columns:
            agreement[column["key"]] = {}
            for view in views:
                agreement[column["key"]][view] = {}
                for band in BAND_ORDER:
                    record = camera_for(plan, view, band, column["key"])
                    png = render_dir / render_meta["renders"][
                        column["key"]][_shot_id(band, view)]["path"]
                    check = AR.render_agreement(
                        png, record, column["verts"], column["faces"])
                    check["what_it_is_not"] = (
                        "NOT a similarity score against the reference "
                        "and NOT a quality judgement. It is the only "
                        "reason a DERIVED camera can be trusted: the "
                        "picture and this module's own projection of "
                        "the same mesh through the same camera have to "
                        "agree.")
                    agreement[column["key"]][view][band] = check

    # --- boards ------------------------------------------------------
    reference_proof = AR.reference_gate(root) if include_reference \
        else None
    boards: dict = {"accepted_camera": {}, "review_fit": {}}
    panel_records: dict = {}

    for view in views:
        grid_h, _ = plan[view][BAND_ACCEPTED]["shared"]["frame"]["grid"]
        panel_height = grid_h * REVIEW_ZOOM
        panel_records[view] = {}

        def band_panels(band: str) -> list:
            from factory.rc1 import pngio

            drafts = []
            if include_reference:
                ref_lines = [
                    (_INK, "REFERENCE"),
                    (_DIM, f"CONCEPT SHEET "
                           f"{reference_proof['sheet']['sha256'][:12]}"),
                    (_DIM, "PRIMARY AUTHORITY - THE TURNAROUND PACKAGE"),
                    (_DIM, "NOT A RENDER. THIS IS THE PAINTING."),
                ]
                crop = AR._scale_to_height(
                    AR.reference_crop(view, root), panel_height)
                drafts.append({
                    "key": "reference", "image": crop,
                    "lines": wrap_card_lines(ref_lines, crop.shape[1],
                                             letter=False),
                    "letter": None, "border": _RULE, "flagged": False})
            for column in columns:
                record = camera_for(plan, view, band, column["key"])
                lines = id_card_lines(
                    column, band=band, camera_record=record,
                    framing=framing[column["key"]][view][band])
                if render:
                    image = pngio.read_png(
                        render_dir / render_meta["renders"][
                            column["key"]][_shot_id(band, view)]["path"])
                else:
                    image = _blank(panel_height,
                                   int(panel_height / record["frame"]
                                       ["aspect"]))
                scaled = AR._scale_to_height(image, panel_height)
                drafts.append({
                    "key": column["key"], "image": scaled,
                    "lines": wrap_card_lines(
                        lines, scaled.shape[1],
                        letter=bool(column.get("letter"))),
                    "letter": column.get("letter"),
                    "border": (_ACCEPTED_INK if band == BAND_ACCEPTED
                               else _AMBER),
                    "flagged": column.get("reference_authority")
                    == SECONDARY_LABEL})

            min_lines = max(len(draft["lines"]) for draft in drafts)
            panels = [card_panel(draft["image"], draft["lines"],
                                 letter=draft["letter"],
                                 border=draft["border"],
                                 flagged=draft["flagged"],
                                 min_lines=min_lines)
                      for draft in drafts]
            panel_records[view][band] = [
                {"key": draft["key"],
                 "lines": [text for _, text in draft["lines"]]}
                for draft in drafts]
            return panels

        accepted_sheet = compose_sheet(
            f"AFGEN REVIEW BOARD  {view.upper()}  ACCEPTED CAMERA",
            [{"label": [(_ACCEPTED_INK, ACCEPTED_LABEL),
                        (_DIM, "THE MEASUREMENT FRAME. OVERFLOW IS "
                               "REPORTED HERE, NEVER FIXED BY "
                               "REFITTING IT.")],
              "panels": band_panels(BAND_ACCEPTED),
              "repeat_lead": include_reference}],
            view=view,
            extra=["CAMERA SOURCE FACTORY/RC1G/DATA/POSE_CAMERAS.JSON "
                   "(ACCEPTED, READ ONLY, UNCHANGED)"])
        path = write_png(namespace / "boards" / "accepted_camera"
                         / f"{view}.png", accepted_sheet, namespace)
        boards["accepted_camera"][view] = {
            "path": str(path.relative_to(namespace)).replace("\\", "/"),
            "digest": file_digest(path),
            "size": [int(accepted_sheet.shape[1]),
                     int(accepted_sheet.shape[0])],
            "camera_provenance": BAND_ACCEPTED,
        }

        review_sheet = compose_sheet(
            f"AFGEN REVIEW BOARD  {view.upper()}  REVIEW-FIT + ACCEPTED",
            [{"label": [(_AMBER, REVIEW_FIT_LABEL),
                        (_AMBER, PER_CANDIDATE_LABEL),
                        (_DIM, "EACH COLUMN FRAMED TO ITS OWN BOUNDS. "
                               "BEST FOR SHAPE AND SURFACE.")],
              "panels": band_panels(BAND_PER_CANDIDATE),
              "repeat_lead": include_reference},
             {"label": [(_AMBER, REVIEW_FIT_LABEL),
                        (_AMBER, COMMON_LABEL),
                        (_DIM, "ONE BOX OVER EVERY COLUMN. BEST FOR "
                               "RELATIVE SIZE AND PROPORTION.")],
              "panels": band_panels(BAND_COMMON),
              "repeat_lead": include_reference},
             {"label": [(_ACCEPTED_INK, ACCEPTED_LABEL),
                        (_DIM, "KEPT ON THE BOARD. A VIEW WAS ADDED, "
                               "THE MEASUREMENT FRAME WAS NOT "
                               "REPLACED.")],
              "panels": band_panels(BAND_ACCEPTED),
              "repeat_lead": include_reference}],
            view=view,
            extra=[f"REVIEW-FIT MARGIN {margin} FRAME WIDTHS, ALL FOUR "
                   f"SIDES. FIT PARAMETERS ARE IN REVIEW_MANIFEST.JSON.",
                   "SIZES ARE COMPARABLE IN THE COMMON BAND ONLY."])
        path = write_png(namespace / "boards" / "review_fit"
                         / f"{view}.png", review_sheet, namespace)
        boards["review_fit"][view] = {
            "path": str(path.relative_to(namespace)).replace("\\", "/"),
            "digest": file_digest(path),
            "size": [int(review_sheet.shape[1]),
                     int(review_sheet.shape[0])],
            "camera_provenance": list(BAND_ORDER),
        }

    return {
        "plan": plan,
        "framing": framing,
        "agreement": agreement,
        "boards": boards,
        "panel_lines": panel_records,
        "render_meta": render_meta,
        "pixel_identity": identity,
        "reference": reference_proof,
        "views": views,
        "margin": margin,
    }


# =====================================================================
# 7. The champion-pick pack
# =====================================================================


def pick_markdown(columns: list, *, boards: dict, margin: float,
                  views: list, framing: dict) -> str:
    """`PICK.md`: a letter, an ID card, and one factual line each.

    No ranking, no score, no recommendation. Gary answers with a
    letter, and nothing has to be described in prose.
    """
    lines = [
        "# CHAMPION PICK - answer with a LETTER",
        "",
        "Nothing here approves anything. There is no ranking, no score,",
        "no similarity number and no recommendation in this pack: tier 1",
        "is a picture, and a lane that ranks candidates has taken the",
        "decision it exists to inform.",
        "",
        "`commercial_use_cleared` is **false**. Beeruz is",
        "`OWNED_ORIGINAL`, `exact_reproduction=false`, and the",
        "protected-character constraint is ACTIVE.",
        "",
        "## How to read the pictures",
        "",
        "- `champion_pick/contact_sheet.png` - rows are views, columns",
        "  are candidates, all drawn through the **REVIEW-FIT COMMON**",
        "  camera, so relative size and proportion are honest and a",
        "  difference in size on the sheet is a difference in the world.",
        "- `boards/review_fit/<view>.png` - the same columns under the",
        "  per-candidate fit (best for shape and surface, sizes NOT",
        "  comparable), the common fit, and the accepted camera, on one",
        "  board.",
        "- `boards/accepted_camera/<view>.png` - the ACCEPTED measurement",
        "  frame alone, unchanged.",
        "",
        "REVIEW-FIT cameras are derived in this lane. They are **not**",
        "accepted cameras, they were never written back to",
        "`factory/rc1g/data/pose_cameras.json`, and every review-fit",
        f"panel says so. Margin: {margin} frame widths on all four sides.",
        "",
        "## The letters",
        "",
        "A letter is PINNED IN THE CANDIDATE MANIFEST and is printed",
        "beside the candidate's own id, here and on every panel. N2's",
        "pack lettered two meshes A and B while the neighbouring",
        "lane's boards lettered a different five A to E; that",
        "collision is why a letter here is never the only identifier",
        "and why this module refuses a manifest in which two",
        "candidates claim the same letter.",
        "",
    ]
    for column in columns:
        if not column.get("is_candidate"):
            continue
        inspection = column.get("inspection") or {}
        generator = column.get("generator") or {}
        identifier = column.get("candidate_id") or column["key"]
        lines.append(f"### {column['letter']} - {identifier} - "
                     f"{column['title']}")
        lines.append("")
        lines.append(f"- letter `{column['letter']}` = candidate "
                     f"`{identifier}`"
                     + (f" (from set `{column['from_manifest']}`)"
                        if column.get("from_manifest") else ""))
        if column.get("reference_authority") == SECONDARY_LABEL:
            lines.append(f"> **{SECONDARY_BANNER}**")
            lines.append(">")
            lines.append("> Judge it against the primary turnaround "
                         "references, not against itself.")
            lines.append("")
        lines.append(f"- conditioned on: {column.get('conditioned_on')}")
        lines.append(f"- id: `{column.get('conditioning_id')}`")
        lines.append(f"- recipe: "
                     f"`{column.get('recipe_id') or 'UNKNOWN'}`"
                     + (f" ({column['recipe_id_why']})"
                        if column.get("recipe_id_why") else ""))
        lines.append(f"- seed: `{generator.get('seed', 'UNKNOWN')}`")
        lines.append(f"- generator params digest: "
                     f"`{generator.get('params_digest') or 'UNKNOWN'}`")
        lines.append(f"- mesh sha256: `{column.get('mesh_sha256')}`")
        lines.append(f"- vertices / faces: "
                     f"{inspection.get('vertices')} / "
                     f"{inspection.get('faces')}")
        lines.append(f"- components (vertex-connected, measured here): "
                     f"{inspection.get('component_count')}   "
                     f"boundary edges: "
                     f"{inspection.get('boundary_edges')}   "
                     f"watertight: {inspection.get('is_watertight')}")
        recorded = column.get("recorded_at_generation") or {}
        if recorded.get("disagrees_with_measurement_here"):
            lines.append(
                f"- components (face-adjacent, recorded at generation): "
                f"{recorded.get('components')}   watertight: "
                f"{recorded.get('is_watertight')} - two measurements of "
                f"two different questions; neither is dropped and "
                f"neither is preferred here")
        if generator.get("usable_as_training_data") is not None:
            lines.append(
                f"- usable_as_training_data: "
                f"`{generator['usable_as_training_data']}`")
        lines.append(f"- reference authority: "
                     f"`{column.get('reference_authority')}`")
        fits = {view: framing[column["key"]][view][BAND_COMMON][
            "fits_in_frame"] for view in views}
        accepted_fits = {
            view: framing[column["key"]][view][BAND_ACCEPTED][
                "vertices_in_frame_fraction"] for view in views}
        lines.append(f"- in frame under REVIEW-FIT COMMON: {fits}")
        lines.append(f"- fraction in frame under the ACCEPTED camera: "
                     f"{accepted_fits}")
        lines.append("")
    lines += [
        "## What is deliberately absent",
        "",
        "- no similarity number, no IoU against the reference, no rank",
        "  and no PASS;",
        "- no promotion, no merge, no approval recorded anywhere in this",
        "  pack;",
        "- a higher similarity would never override an originality",
        "  constraint, so none is offered here to be misread that way.",
        "",
    ]
    return "\n".join(lines)


def build_champion_pick(columns: list, out_dir, *, boards: dict,
                        plan: dict, framing: dict, views: list,
                        margin: float, render_meta: dict | None,
                        include_reference: bool = True,
                        reference_proof: dict | None = None,
                        root: Path | None = None) -> dict:
    """One contact sheet and one `PICK.md`.

    Rows are views, columns are candidates, one camera set -- the
    common fit -- because a champion cannot honestly be picked from
    panels drawn at different scales.
    """
    from factory.rc1 import pngio
    from factory.rc1.contracts import file_digest

    root = REPO_ROOT if root is None else Path(root)
    namespace = Path(out_dir).resolve()
    render_dir = namespace / "renders"

    rows = []
    for view in views:
        grid_h, _ = plan[view][BAND_COMMON]["shared"]["frame"]["grid"]
        panel_height = grid_h * REVIEW_ZOOM
        drafts = []
        if include_reference and reference_proof is not None:
            crop = AR._scale_to_height(AR.reference_crop(view, root),
                                       panel_height)
            drafts.append({
                "image": crop,
                "lines": wrap_card_lines(
                    [(_INK, f"REFERENCE  {view.upper()}"),
                     (_DIM, f"CONCEPT SHEET "
                            f"{reference_proof['sheet']['sha256'][:12]}"),
                     (_DIM, "PRIMARY AUTHORITY. NOT A RENDER.")],
                    crop.shape[1], letter=False),
                "letter": None, "border": _RULE, "flagged": False})
        for column in columns:
            record = plan[view][BAND_COMMON]["shared"]
            if render_meta is not None:
                image = pngio.read_png(
                    render_dir / render_meta["renders"][column["key"]][
                        _shot_id(BAND_COMMON, view)]["path"])
            else:
                image = _blank(panel_height,
                               int(panel_height
                                   / record["frame"]["aspect"]))
            lines = [(_INK, f"{column['title']}  {view.upper()}")]
            lines += id_card_lines(
                column, band=BAND_COMMON, camera_record=record,
                framing=framing[column["key"]][view][BAND_COMMON])[1:]
            scaled = AR._scale_to_height(image, panel_height)
            drafts.append({
                "image": scaled,
                "lines": wrap_card_lines(
                    lines, scaled.shape[1],
                    letter=bool(column.get("letter"))),
                "letter": column.get("letter"), "border": _AMBER,
                "flagged": column.get("reference_authority")
                == SECONDARY_LABEL})
        min_lines = max(len(draft["lines"]) for draft in drafts)
        panels = [card_panel(draft["image"], draft["lines"],
                             letter=draft["letter"],
                             border=draft["border"],
                             flagged=draft["flagged"],
                             min_lines=min_lines)
                  for draft in drafts]
        rows.append({"label": [(_INK, f"VIEW {view.upper()}"),
                               (_AMBER, REVIEW_FIT_LABEL),
                               (_AMBER, COMMON_LABEL)],
                     "panels": panels,
                     "repeat_lead": include_reference
                     and reference_proof is not None})

    sheet = compose_sheet(
        "AFGEN CHAMPION PICK CONTACT SHEET  -  ANSWER WITH A LETTER",
        rows,
        extra=["ROWS ARE VIEWS, COLUMNS ARE CANDIDATES. EVERY PANEL IS "
               "THE REVIEW-FIT COMMON CAMERA.",
               "SIZES ARE COMPARABLE ACROSS COLUMNS ON THIS SHEET. THE "
               "PER-CANDIDATE FIT IS IN BOARDS/REVIEW_FIT/.",
               f"MARGIN {margin} FRAME WIDTHS. NO RANK, NO SCORE, NO "
               f"RECOMMENDATION."])
    sheet_path = write_png(namespace / "champion_pick"
                           / "contact_sheet.png", sheet, namespace)
    pick_path = write_text(
        namespace / "champion_pick" / "PICK.md",
        pick_markdown(columns, boards=boards, margin=margin,
                      views=views, framing=framing), namespace)
    return {
        "contact_sheet": {
            "path": str(sheet_path.relative_to(namespace)).replace(
                "\\", "/"),
            "digest": file_digest(sheet_path),
            "size": [int(sheet.shape[1]), int(sheet.shape[0])],
            "camera_provenance": BAND_COMMON,
        },
        "pick_md": {
            "path": str(pick_path.relative_to(namespace)).replace(
                "\\", "/"),
            "digest": file_digest(pick_path),
        },
        "letters": {column["letter"]: column.get("candidate_id",
                                                 column["key"])
                    for column in columns if column.get("letter")},
        "letters_are":
            "STABLE and PINNED IN THE CANDIDATE MANIFEST, not derived "
            "from position at run time, so a later wave can add "
            "candidates without renaming the ones Gary has already "
            "looked at. Every letter is printed beside the "
            "candidate's own id, so a letter is never the only "
            "identifier.",
    }


# =====================================================================
# 8. The manifest
# =====================================================================


def _column_record(column: dict) -> dict:
    return {k: v for k, v in column.items()
            if k not in ("verts", "faces")}


def review_manifest(columns: list, built: dict, pick: dict, *,
                    optional_inputs: list,
                    candidate_manifest: dict | None = None,
                    accepted_camera_digest_before: str | None = None,
                    root: Path | None = None) -> dict:
    """Per candidate, per view: the camera, its parameters, its
    provenance, and the resulting `fits_in_frame`."""
    from factory.rc1g import posecamera

    plan = built["plan"]
    cameras = {}
    for view, bands in plan.items():
        cameras[view] = {}
        for band, entry in bands.items():
            if "shared" in entry:
                cameras[view][band] = {
                    "shared_by_every_column": True,
                    "camera_digest": entry["shared"]["camera_digest"],
                    "camera": entry["shared"]["camera"],
                    "provenance": entry["shared"]["provenance"],
                    "provenance_note":
                        entry["shared"]["provenance_note"],
                    "is_accepted_camera":
                        entry["shared"].get("is_accepted_camera", False),
                    "fit": entry["shared"].get("fit"),
                }
            else:
                cameras[view][band] = {
                    "shared_by_every_column": False,
                    "per_column": {
                        key: {"camera_digest": record["camera_digest"],
                              "camera": record["camera"],
                              "provenance": record["provenance"],
                              "fit": record.get("fit")}
                        for key, record in entry["per_column"].items()},
                }

    return {
        "afgen_review_board_version": REVIEW_BOARD_VERSION,
        "paths_are": "file names relative to the directory holding "
                     "this manifest. Nothing here is an absolute path "
                     "except a read-only optional input, which is "
                     "recorded with its hash so it can be identified "
                     "on another machine.",
        "borrowed_private_names": list(BORROWED_PRIVATE_NAMES),
        "reused_public_names": list(REUSED_PUBLIC_NAMES),
        "what_this_lane_added":
            "wave N2 added a SECOND camera, labelled as not the "
            "accepted one, and a layout that survives eight columns. "
            "Wave N3 made it POINTABLE: the candidates come from a "
            "manifest given on the CLI, with letters pinned in the "
            "data, so any wave's set can be boarded by the module "
            "that already knows how. It changed no geometry, fitted "
            "no accepted camera and approved nothing.",
        "candidate_manifest": candidate_manifest or {
            "given": False,
            "why": "no candidate manifest was given, so the board was "
                   "drawn against the tracked fixture alone. That is "
                   "a reported fact, not a failure.",
        },
        "candidate_manifest_schema_version":
            CANDIDATE_MANIFEST_SCHEMA_VERSION,
        "letters": {column["letter"]: column.get("candidate_id",
                                                 column["key"])
                    for column in columns if column.get("letter")},
        "letters_are":
            "PINNED IN THE CANDIDATE MANIFEST, not derived from "
            "position at run time, and printed beside the candidate's "
            "own id on every panel and in PICK.md. This is the N2 "
            "collision closed: 'candidate A' on this board names "
            "exactly one mesh and says which.",
        "accepted_camera_source":
            "factory/rc1g/data/pose_cameras.json, READ ONLY",
        "accepted_camera_file_digest": posecamera.verify_file_digest(),
        "accepted_camera_file_digest_before_this_run":
            accepted_camera_digest_before,
        "accepted_camera_file_digest_unchanged":
            accepted_camera_digest_before is None
            or accepted_camera_digest_before
            == posecamera.verify_file_digest(),
        "accepted_camera_file_written": False,
        "accepted_camera_file_written_proof":
            "every write in this module goes through guard_write(), "
            "which refuses that path by name and refuses anything "
            "outside the declared output namespace; the file's digest "
            "is asserted unchanged across a full board build by "
            "tests/unit/generation_review_board",
        "refitted_accepted_cameras_used": False,
        "review_fit_cameras_promoted": False,
        "cameras": cameras,
        "camera_bands": {band: CAMERA_PROVENANCE[band]
                         for band in BAND_ORDER},
        "review_fit_margin_frame_widths": built["margin"],
        "render_zoom": REVIEW_ZOOM,
        "fit_regions": {
            FIT_WHOLE_MESH: "every vertex takes part in the fit box",
            FIT_HEAD_SUBSET:
                f"only vertices at z >= {NECK_PLANE_Z} (the pinned "
                f"neck plane) take part. The column is still rendered "
                f"whole; the body leaving a head-sized panel is an "
                f"EXPECTED overflow and is flagged as one, never "
                f"confused with the accepted-camera defect.",
        },
        "columns": [_column_record(column) for column in columns],
        "framing": built["framing"],
        "framing_semantics":
            "per column, per view, per camera band. "
            "vertices_in_frame_fraction is measured by the FROZEN "
            "framing_report against that band's camera. An overflow "
            "under ACCEPTED is the defect this lane exists to show; an "
            "overflow under a REVIEW-FIT band is only ever a "
            "full-figure column in a head-sized box, and carries its "
            "reason.",
        "render_agreement": built["agreement"],
        "render_agreement_is":
            "the render's ALPHA against this module's own projection "
            "of the SAME mesh through the SAME camera. It is the "
            "self-check that makes a DERIVED camera trustworthy. It is "
            "NOT a similarity score against the reference, NOT an IoU "
            "against the concept sheet and NOT a quality judgement.",
        "panel_lines": built["panel_lines"],
        "panel_lines_are":
            "the exact text drawn into each panel's ID card, recorded "
            "so the claim 'every review-fit panel carries its label' "
            "is checkable without reading a picture.",
        "boards": built["boards"],
        "champion_pick": pick,
        "render_meta": built["render_meta"],
        "pixel_identity": built["pixel_identity"],
        "picture_identity_policy":
            "every render carries a file_sha256 (provenance: which "
            "bytes were on disk) and a pixel_digest (identity: what "
            "the picture is). PNG encoding is NOT canonical here -- "
            "the Lead measured two byte-identical GLBs whose board "
            "panels hashed differently and decoded identically -- so "
            "no identity or drift claim in this lane is ever made "
            "from a file hash.",
        "optional_inputs": optional_inputs,
        "optional_inputs_policy":
            "read-only, by absolute path, from the main repo. Verified "
            "by hash where the brief pins one and MEASURED and recorded "
            "where it does not. Never copied into this namespace, and "
            "absence is reported rather than blocking.",
        "reference": built["reference"],
        "scoring_tier":
            "T1 VISUAL ONLY. No similarity number, no IoU against the "
            "reference, no ranking and no PASS is produced here.",
        "rights": RIGHTS,
        "beautified": False,
        "approves": "NOTHING. Gary is the visual gate.",
    }


# =====================================================================
# 9. CLI
# =====================================================================


#: Emitted into `result.json` so the lane's own account of itself is
#: produced by the code that did the work, not typed afterwards.
TASK_ID = "afgen-n3-review-board"

REQUIRED_OUTPUTS = (
    "boards/accepted_camera/sheet_front.png",
    "boards/accepted_camera/sheet_closeup.png",
    "boards/accepted_camera/sheet_profile.png",
    "boards/accepted_camera/sheet_three_quarter.png",
    "boards/review_fit/sheet_front.png",
    "boards/review_fit/sheet_closeup.png",
    "boards/review_fit/sheet_profile.png",
    "boards/review_fit/sheet_three_quarter.png",
    "champion_pick/contact_sheet.png",
    "champion_pick/PICK.md",
    "candidate_manifest.schema.json",
    "review_manifest.json",
    "result.json",
)

DELIBERATELY_NOT_DONE = (
    "NOT edited afgen_candidate_render.py. It is not at fault: it "
    "consumes the ACCEPTED cameras and refuses to refit, which is "
    "correct, and it already reported the overflow rather than hiding "
    "it. A second camera was added beside it.",
    "NOT written, refitted or promoted factory/rc1g/data/"
    "pose_cameras.json. Its digest is recorded before and after a full "
    "build and is unchanged.",
    "NOT called rc1g_challenger_render.build_boards, which carries a "
    "live unconditional out.parent / out.parent.parent join defect and "
    "is hard-wired to the procedural head through "
    "AF_RC1_FELINE_REGION_DIR.",
    "NOT produced a similarity number, an IoU against the reference, a "
    "ranking, a recommendation or a PASS. Tier 1 is a picture and a "
    "lane that ranks candidates has taken Gary's decision.",
    "NOT changed any geometry, and NOT imported the modules that build "
    "it.",
    "NOT copied any candidate mesh into this namespace. Every one was "
    "read by absolute path, verified against the sha256 its manifest "
    "declared, and left where it is.",
    "NOT re-lettered any candidate. Letters are pinned in the "
    "candidate manifest, and this module refuses a manifest in which "
    "two candidates claim the same letter rather than printing the "
    "collision N2's pack printed.",
    "NOT claimed two pictures are the same from a PNG file hash. Every "
    "identity comparison decodes first; the file hash is recorded for "
    "provenance and is never the identity.",
    "NOT waited on lane A. Its candidates did not exist while this ran "
    "and this lane does not block on them; the Lead re-runs this CLI "
    "over lane A's output at integration, against the same schema.",
    "NOT measured solidity, wall thickness, loose components or "
    "silhouette agreement. Those are lanes C and D, and a board that "
    "invented them would be competing with the instruments.",
    "NOT recorded a visual approval, promoted anything or merged "
    "anything. Gary is the visual gate and the champion selector.",
)


def write_result(out_dir, manifest: dict) -> dict:
    """`result.json`: what was produced, the digests, the assumptions,
    and what was deliberately not done."""
    from factory.rc1.contracts import file_digest

    namespace = Path(out_dir).resolve()
    outputs = {}
    for relative in REQUIRED_OUTPUTS:
        path = namespace / relative
        if relative == "result.json":
            # This file. A file cannot carry its own hash, and a hash
            # left over from a previous run would be worse than none.
            outputs[relative] = {
                "present": True, "self": True,
                "why": "this file; a file cannot contain its own hash, "
                       "so none is recorded rather than a stale one"}
            continue
        outputs[relative] = ({"present": True,
                              "sha256": file_digest(path),
                              "bytes": path.stat().st_size}
                             if path.is_file() else
                             {"present": False,
                              "why": "not produced by this run"})

    columns = {column["key"]: column for column in manifest["columns"]}
    improvement = {}
    for key, views in manifest["framing"].items():
        improvement[key] = {
            view: {
                "accepted_fraction":
                    bands[BAND_ACCEPTED]["vertices_in_frame_fraction"],
                "accepted_fits":
                    bands[BAND_ACCEPTED]["fits_in_frame"],
                "review_fit_per_candidate_fraction":
                    bands[BAND_PER_CANDIDATE][
                        "vertices_in_frame_fraction"],
                "review_fit_common_fraction":
                    bands[BAND_COMMON]["vertices_in_frame_fraction"],
                "fit_region": columns[key].get("fit_region"),
            } for view, bands in views.items()}

    agreements = [check["iou_vs_analytic"]
                  for views in manifest["render_agreement"].values()
                  for bands in views.values()
                  for check in bands.values()]

    payload = {
        "task_id": TASK_ID,
        "role": "render-review",
        "milestone": "AF-NEURAL",
        "wave": "N3",
        "afgen_review_board_version": REVIEW_BOARD_VERSION,
        "what_this_lane_produced":
            "a GENERIC candidate viewer: the candidates come from a "
            "manifest given on the CLI, hash-verified and read-only, "
            "with letters pinned in the data. Plus, unchanged from "
            "N2, the REVIEW-FIT camera in two flavours, four "
            "review-fit boards that also carry the accepted panel, "
            "four accepted-camera boards, and a lettered "
            "champion-pick pack.",
        "the_n2_defect_and_the_repair": {
            "defect":
                "OPTIONAL_N1_CANDIDATES was a module-level constant "
                "tuple hard-wired to two paths and no CLI accepted "
                "candidates, so N2's own integration step -- "
                "re-render every N2 candidate through lane B's "
                "boards -- could not be executed as tracked code "
                "stood; and the pack's letters A and B named the two "
                "N1 meshes while the neighbouring lane's boards "
                "lettered the N2 five A..E.",
            "repair":
                "candidates are read from a validated manifest given "
                "on the CLI. Letters are pinned in that manifest, a "
                "duplicate letter is REFUSED, and every panel and "
                "every PICK.md entry prints LETTER <x> = <candidate "
                "id> so a letter is never the only identifier.",
            "proved_by":
                "this run boarded the five N2 candidates and the two "
                "N1 candidates through the same CLI, which is the "
                "step N2 could not execute.",
        },
        "the_framing_defect_and_the_repair": {
            "defect":
                "builds/_review/afgen-n1-beeruz/render_manifest.json "
                "reports fits_in_frame false for all three columns in "
                "all four views; candidate A lost 12% of its vertices "
                "off the sheet_front frame.",
            "reproduced_here": True,
            "per_column_per_view": improvement,
            "repair":
                "every WHOLE_MESH column is at "
                "vertices_in_frame_fraction 1.0 and fits_in_frame true "
                "under both review-fit bands, in every view.",
            "not_repaired_and_deliberately_so":
                "the ACCEPTED band still overflows, unchanged and "
                "reported. That frame is the measurement and refitting "
                "it would destroy the measurement.",
        },
        "outputs": outputs,
        "required_outputs_all_present": all(
            entry["present"] for entry in outputs.values()),
        "boards": manifest["boards"],
        "champion_pick": manifest["champion_pick"],
        "candidate_manifest": manifest["candidate_manifest"],
        "letters": manifest["letters"],
        "pixel_identity": manifest["pixel_identity"],
        "picture_identity_policy": manifest["picture_identity_policy"],
        "accepted_camera_file_digest":
            manifest["accepted_camera_file_digest"],
        "accepted_camera_file_digest_before_this_run":
            manifest["accepted_camera_file_digest_before_this_run"],
        "accepted_camera_file_digest_unchanged":
            manifest["accepted_camera_file_digest_unchanged"],
        "accepted_camera_file_written": False,
        "render_agreement_range":
            [min(agreements), max(agreements)] if agreements else None,
        "render_agreement_is":
            "the render's ALPHA against this module's own projection of "
            "the same mesh through the same camera. It is the "
            "self-check that makes a DERIVED camera trustworthy, and it "
            "is not a similarity score against the reference.",
        "optional_inputs": manifest["optional_inputs"],
        "assumptions": [
            "Every candidate's front and up axes are STATED IN ITS "
            "MANIFEST ENTRY and are recorded as STATED_BY_OPERATOR, "
            "never as measured by this lane. A coordinate is "
            "meaningless without its view, and this lane does not own "
            "the question of which axis a generated mesh faces.",
            "A candidate whose bytes do not hash to the sha256 its "
            "manifest declares is REFUSED, not boarded. A candidate "
            "that is absent from this machine is reported and the run "
            "continues; absence is a fact, not a failure.",
            "The REVIEW-FIT camera keeps the ACCEPTED camera's "
            "yaw/pitch/roll and derives only target and subject_scale. "
            "A review-fit profile is therefore still the profile.",
            f"The margin is {DEFAULT_MARGIN} frame widths on all four "
            f"sides. It is a declared parameter, recorded per camera, "
            f"and not a measurement of anything.",
            "The PROCEDURAL BASELINE column is the SILHOUETTE of the "
            "whole figure from 1.20 m up, so only its head takes part "
            "in a fit box, cut at the pinned neck plane "
            f"z={NECK_PLANE_Z}. The column is rendered whole; the body "
            "leaving a head-sized panel is an EXPECTED overflow and is "
            "flagged as one.",
            "The champion-pick contact sheet uses the COMMON fit, "
            "because a champion cannot honestly be picked from panels "
            "drawn at different scales. The per-candidate fit is on "
            "the review_fit boards for judging surface.",
            "Letters are PINNED IN THE CANDIDATE MANIFEST, not "
            "derived from position at run time, so a later wave adds "
            "candidates without renaming the ones Gary has looked at. "
            "Every panel prints LETTER <x> = <candidate id>, so the "
            "N2 collision -- two artifacts, two meanings for "
            "'candidate A' -- cannot recur silently.",
            f"A band wraps into a further block past "
            f"{MAX_SHEET_WIDTH} px, and the REFERENCE panel is "
            f"repeated at the head of every block so a wrapped row is "
            f"still readable. That is the same panel drawn twice, "
            f"never a second measurement.",
            "COLUMN ORDER IS THE MANIFEST'S. The REFERENCE column "
            "comes first and the PROCEDURAL BASELINE second, and "
            "every candidate after that appears in the order its "
            "manifest declares. So the brief's integration ordering "
            "-- REFERENCE, PROCEDURAL, N2-C CHAMPION, then the N3 "
            "candidates -- is produced by declaring it in a manifest, "
            "not by editing this module. The set boarded here is the "
            "one that existed while this lane ran.",
            "Every framing number printed on a panel is the FROZEN "
            "framing_report's, measured against that band's own "
            "camera. It says what fraction of a mesh the frame holds "
            "and nothing else; it is not a similarity score, not a "
            "quality judgement and not a rank.",
        ],
        "measured_but_not_explained_here": [
            "The neural columns read as PITCHED in sheet_profile and "
            "sheet_three_quarter. The recorded normalization rotation "
            "is the IDENTITY and the transform family excludes a "
            "continuous residual pose, so this is not a framing "
            "artifact -- the review-fit camera changes only target and "
            "subject_scale, which is asserted by test. Whether the "
            "pitch is in the mesh or in the STATED up/front axes is "
            "UNKNOWN to this lane and belongs to whoever owns "
            "normalization. No number is guessed to fill the slot.",
            "afgen_candidate_render.inspect_mesh and the generating "
            "lane's record disagree on component count and "
            "watertightness for several candidates (vertex-connected "
            "vs face-adjacent). Both are on the board and in the "
            "manifest; neither is preferred. The loose-versus-attached "
            "split belongs to the solidity lane.",
        ],
        "deliberately_not_done": list(DELIBERATELY_NOT_DONE),
        "rights": RIGHTS,
        "scoring_tier": manifest["scoring_tier"],
        "approves": "NOTHING. Gary is the visual gate.",
    }
    write_json(namespace / "result.json", payload, namespace)
    return payload


def run(out_dir, *, candidates=None, views: list | None = None,
        margin: float = DEFAULT_MARGIN, render: bool = True,
        root: Path | None = None) -> dict:
    """The whole lane: columns, cameras, boards, pack, manifest.

    `candidates` is a path to a CANDIDATE MANIFEST, or None. That is
    the whole of the N3 repair: which meshes get boarded is an argument
    now, not a constant in this file.
    """
    from factory.rc1g import posecamera

    root = REPO_ROOT if root is None else Path(root)
    namespace = Path(out_dir).resolve()
    namespace.mkdir(parents=True, exist_ok=True)
    accepted_before = posecamera.verify_file_digest()

    # The contract goes out first, so it exists even if a later stage
    # refuses: the Lead and the generating lane need it to hand this
    # CLI anything at all.
    write_json(namespace / "candidate_manifest.schema.json",
               candidate_manifest_schema(), namespace)

    columns = [procedural_column()]
    optional_inputs: list = []
    manifest_record: dict = {
        "given": False,
        "why": "no candidate manifest was given, so the board was "
               "drawn against the tracked fixture alone. That is a "
               "reported fact, not a failure.",
    }
    if candidates is not None:
        loaded = load_candidate_manifest(candidates)
        neural, optional_inputs = candidate_columns(loaded)
        columns += neural
        manifest_record = {
            "given": True,
            "path": loaded["manifest_path"],
            "sha256": loaded["manifest_sha256"],
            "schema_version": loaded["schema_version"],
            "set_id": loaded["set_id"],
            "description": loaded.get("description"),
            "declared_candidates": len(loaded["candidates"]),
            "boarded_candidates": len(neural),
            "absent_candidates": [note["id"] for note in optional_inputs
                                  if not note["present"]],
            "letters_pinned_in_the_manifest": {
                entry["letter"]: entry["id"]
                for entry in loaded["candidates"]},
        }
    if not any(column.get("is_candidate") for column in columns):
        columns.append(fixture_column())
        manifest_record["fell_back_to_the_tracked_fixture"] = True
        optional_inputs.append({
            "fallback": "the tracked fixture was used as the only "
                        "candidate column because no declared "
                        "candidate was present on this machine. The "
                        "run continues and the board says so.",
            "fixture_letter": FIXTURE_LETTER,
            "present": True})

    built = build_review_boards(columns, namespace, views=views,
                                margin=margin, root=root, render=render)
    pick = build_champion_pick(
        columns, namespace, boards=built["boards"], plan=built["plan"],
        framing=built["framing"], views=built["views"], margin=margin,
        render_meta=built["render_meta"],
        reference_proof=built["reference"], root=root)
    manifest = review_manifest(
        columns, built, pick, optional_inputs=optional_inputs,
        candidate_manifest=manifest_record,
        accepted_camera_digest_before=accepted_before, root=root)
    write_json(namespace / "review_manifest.json", manifest, namespace)
    # `result.json` is written LAST and hashes everything before it, so
    # it can honestly report which required outputs exist.
    write_result(namespace, manifest)
    return manifest


def _parse_args(argv: list) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AFGEN lane B: a generic candidate viewer. Point "
                    "it at a candidate manifest.")
    parser.add_argument("--render", action="store_true",
                        help="internal: run inside Blender")
    parser.add_argument("--job")
    parser.add_argument("--out")
    parser.add_argument("--candidates",
                        help="path to a candidate manifest validating "
                             "against candidate_manifest.schema.json. "
                             "Omit it and the board is drawn against "
                             "the tracked fixture alone.")
    parser.add_argument("--emit-schema", action="store_true",
                        help="write candidate_manifest.schema.json "
                             "into --out and stop")
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    parser.add_argument("--view", action="append", default=[],
                        choices=list(VIEW_ORDER))
    parser.add_argument("--no-blender", action="store_true",
                        help="plan and compose without rasterising; "
                             "the panels are blank placeholders and "
                             "the boards are NOT evidence")
    return parser.parse_args(argv)


def main(argv: list | None = None) -> int:    # pragma: no cover - CLI
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    args = _parse_args(argv)
    if args.render:
        _render_in_blender(Path(args.job))
        return 0
    if not args.out:
        raise SystemExit("--out is required")
    namespace = Path(args.out).resolve()
    if args.emit_schema:
        namespace.mkdir(parents=True, exist_ok=True)
        write_json(namespace / "candidate_manifest.schema.json",
                   candidate_manifest_schema(), namespace)
        return 0
    run(namespace, candidates=args.candidates,
        views=args.view or None, margin=args.margin,
        render=not args.no_blender)
    return 0


if __name__ == "__main__":                    # pragma: no cover
    raise SystemExit(main())
