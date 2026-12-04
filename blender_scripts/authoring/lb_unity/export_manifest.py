"""AF-R14 / Z6 -- the Blender-side producer for `af-blender-export-manifest/1`.

`factory/avatar/semantics.py` has compared a Blender export manifest against
a Unity import manifest since lane `z-parity` landed. Nothing has ever
written either document. Grepping the whole tree for the two schema strings
returned the validator's own constants and the contract's declaration and
nothing else: **the validator was not merely unwired, it was unrunnable on
real data.** This module is the missing half on the Blender side.

WHAT THIS EMITS IS DERIVED FROM THE VALIDATOR, NOT FROM THE CONTRACT'S PROSE.
`HAND_FIELDS`, `MEASUREMENT_FIELDS` and `BLOCKS` below were obtained by
instrumenting every dict handed to `semantics.compare_semantics` with a
recording proxy and forcing every conditional branch, so the list is what the
code READS rather than what the contract advertises. That derivation is not a
one-off: `tests/unit/avatar/test_semantics_producer.py` re-runs it and fails
if `semantics.py` ever starts reading a field this producer does not emit.

THE PRODUCER NEVER INVENTS A VALUE. Every builder below takes its
measurements as REQUIRED keyword arguments; there is no default that lets a
caller silently omit a quantity and still get a well-formed block. A quantity
Blender genuinely cannot measure is written as the string `UNMEASURED`, which
`semantics._is_missing` treats as an absence, so the comparison FAILS. That
is the intended outcome and it must never be smoothed over: a producer that
writes a plausible number for something it did not measure is the exact
failure this layer exists to catch.

CONSEQUENCE, STATED UP FRONT. Run against Lord Zyvrax today this producer
emits `acromion_surface_width_mm: UNMEASURED`, because no acromion SURFACE
tape exists anywhere in the committed evidence -- the contract says so itself
and refuses to invent one. The comparison therefore returns
`BLENDER_UNITY_PARITY_FAIL`. **That is the producer working, not the producer
being broken.** The remedy is somebody measuring a surface landmark, never
relaxing the requirement.

NO BLENDER AT IMPORT TIME. `bpy` is imported inside the `survey_*` helpers
only, so this module imports and is fully testable in an ordinary host-side
pytest run. The capacity-1 geometry lease is held elsewhere; a later
lease-holder runs `survey_*` and feeds the results to
`build_export_manifest`.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.avatar import semantics as semantics_mod  # noqa: E402
from factory.motion.contracts import canonical_json  # noqa: E402

#: Single source of truth -- taken from the validator, never restated.
SCHEMA = semantics_mod.EXPORT_SCHEMA

PRODUCER = "blender_scripts/authoring/lb_unity/export_manifest.py"
PRODUCER_VERSION = "z6-blender-export-manifest-1"

#: What this producer writes for a quantity it could not measure. It is one
#: of `semantics.MISSING_TOKENS`, so the validator treats it as an absence
#: and fails, rather than as a value and passes.
UNMEASURED = "UNMEASURED"

HAND_SIDES = ("Left", "Right")

#: Every field `semantics.py` reads off ONE hand block. DERIVED BY
#: MEASUREMENT from `check_hand_digit_structure`, not transcribed.
HAND_FIELDS = (
    "digits_declared",
    "digit_geometry_count",
    "ring_bones",
    "ring_vertex_groups",
    "ring_vertices",
    "orphan_weight_groups",
    "geometry_regions",
)

#: Every field `semantics.py` reads off ONE measurement entry. `landmark`
#: and `landmark_used` are DIFFERENT THINGS and both are read --
#: `landmark` is the contract's declared definition of the quantity,
#: `landmark_used` is what this producer actually used. Echoing the
#: contract's `landmark` into `landmark_used` restates what we were
#: SUPPOSED to measure rather than what we DID, and the validator reports
#: a disagreement between the two, so they are emitted independently.
MEASUREMENT_FIELDS = (
    "value_mm",
    "landmark",
    "landmark_used",
    "measured_generation",
    "status",
    "aliases",
    "fed_as",
)

#: Top-level blocks the validator descends into on the export side.
#: `humanoid` is deliberately NOT here: `compare_humanoid` reads it off the
#: IMPORT manifest only, so a Blender producer that emitted one would be
#: writing a document nothing reads.
BLOCKS = ("hands", "measurements", "skeleton")


class ProducerError(RuntimeError):
    """The producer was asked to record something it cannot stand behind."""


# --------------------------------------------------------------------
# Contract-driven vocabulary
# --------------------------------------------------------------------

def forbidden_tokens(contract: dict) -> dict:
    """The forbidden bone / vertex-group / region names, FROM THE CONTRACT.

    Nothing here hardcodes the string "Ring". A producer that hardcoded the
    token would keep passing after a contract renamed it, which is the same
    class of defect as a gate keyed off a generation id.
    """
    forbidden = (contract.get("hands") or {}).get("forbidden") or {}
    return {
        "bones": tuple(forbidden.get("bones") or ()),
        "vertex_groups": tuple(forbidden.get("vertex_groups") or ()),
        "geometry_regions": tuple(forbidden.get("geometry_regions") or ()),
    }


def expected_digit_count(contract: dict) -> int:
    return (contract.get("hands") or {}).get("digit_count", 4)


def _matches(name: str, tokens) -> bool:
    return any(token in name for token in tokens)


def _is_seq(value) -> bool:
    return isinstance(value, (list, tuple, set))


# --------------------------------------------------------------------
# Block builders -- pure, and every measurement is REQUIRED
# --------------------------------------------------------------------

def hand_block(*, digits_declared, digit_geometry_count, ring_bones,
               ring_vertex_groups, ring_vertices, orphan_weight_groups,
               geometry_regions) -> dict:
    """One hand's block. Every argument is required, on purpose.

    There is no `hand_block()` with defaults, because the cheapest way to
    manufacture a false green here is to let a caller omit the field it did
    not measure and have the builder fill in an innocent-looking `[]` or
    `0`. An empty list is a MEASUREMENT -- it says "I looked and found
    none". A caller that did not look must pass `UNMEASURED` explicitly.
    """
    return {
        "digits_declared": digits_declared,
        "digit_geometry_count": digit_geometry_count,
        "ring_bones": (list(ring_bones) if _is_seq(ring_bones)
                       else ring_bones),
        "ring_vertex_groups": (list(ring_vertex_groups)
                               if _is_seq(ring_vertex_groups)
                               else ring_vertex_groups),
        "ring_vertices": ring_vertices,
        "orphan_weight_groups": (list(orphan_weight_groups)
                                 if _is_seq(orphan_weight_groups)
                                 else orphan_weight_groups),
        "geometry_regions": (list(geometry_regions)
                             if _is_seq(geometry_regions)
                             else geometry_regions),
    }


def _status_for(value_mm) -> str:
    if isinstance(value_mm, (int, float)) and not isinstance(value_mm, bool):
        return "MEASURED"
    return UNMEASURED


def measurement(*, value_mm, landmark_used, measured_generation,
                landmark=None, status=None, aliases=None,
                fed_as=None) -> dict:
    """One measurement entry.

    `value_mm`, `landmark_used` and `measured_generation` are the three
    fields the live contract's `_producer_requirements` demands of every
    required measurement, and they are required here for the same reason.
    """
    entry = {
        "value_mm": value_mm,
        "landmark_used": landmark_used,
        "measured_generation": measured_generation,
        "status": status if status is not None else _status_for(value_mm),
    }
    if landmark is not None:
        entry["landmark"] = landmark
    if aliases is not None:
        entry["aliases"] = list(aliases)
    if fed_as is not None:
        entry["fed_as"] = fed_as
    return entry


def unmeasured_measurement(why: str, *, landmark=None) -> dict:
    """A measurement this producer could NOT take, recorded honestly.

    This fails the comparison. It is meant to. `why` is carried so the
    reader learns what is missing rather than only that something is.
    """
    entry = measurement(value_mm=UNMEASURED, landmark_used=UNMEASURED,
                        measured_generation=None, landmark=landmark,
                        status=UNMEASURED)
    entry["unmeasured_why"] = why
    return entry


def skeleton_block(*, bones, bone_count=None) -> dict:
    """The skeleton block.

    `bone_count` is emitted even though `compare_skeleton` reads it ONLY
    when the contract declares a non-null `skeleton.core_bone_count` --
    which `lord-zyvrax` does not, having withdrawn the 48 it had taken
    from a different character's rig. The field is written now so the
    check becomes live the moment the Z1-B identity lane restores a
    count, rather than needing a second producer change then.
    """
    resolved = bone_count
    if resolved is None and _is_seq(bones):
        resolved = len(bones)
    return {
        "bones": list(bones) if _is_seq(bones) else bones,
        "bone_count": resolved,
    }


def build_export_manifest(*, generation, hands, measurements, skeleton,
                          source_blend=None, source_blend_sha256=None,
                          produced_utc=None, notes=None) -> dict:
    """Assemble one `af-blender-export-manifest/1`.

    `generation`, `source_blend` and `source_blend_sha256` are NOT read by
    `semantics.py` -- measured, not assumed. They are emitted anyway
    because the contract's `provenance.staleness_rule` says a measurement
    whose generation differs from the one under certification is STALE,
    and a document that does not say which generation it describes cannot
    ever have that rule applied to it. See the report for the standing
    finding that the staleness rule still has no reader.
    """
    missing = [side for side in HAND_SIDES if side not in (hands or {})]
    if missing:
        raise ProducerError(
            f"no hand block for {missing}; a hand that was not surveyed "
            f"must be recorded explicitly, never omitted -- an omitted "
            f"hand generates no findings at all")
    manifest = {
        "schema": SCHEMA,
        "producer": PRODUCER,
        "producer_version": PRODUCER_VERSION,
        "generation": generation,
        "hands": {side: hands[side] for side in HAND_SIDES},
        "measurements": dict(measurements or {}),
        "skeleton": dict(skeleton or {}),
    }
    if source_blend is not None:
        manifest["source_blend"] = str(source_blend)
    if source_blend_sha256 is not None:
        manifest["source_blend_sha256"] = source_blend_sha256
    if produced_utc is not None:
        manifest["produced_utc"] = produced_utc
    if notes is not None:
        manifest["notes"] = notes
    return manifest


# --------------------------------------------------------------------
# Self-check -- report the verdict, never suppress it
# --------------------------------------------------------------------

def self_check(manifest: dict, contract: dict) -> dict:
    """Run the real validator over what we are about to write.

    This exists so a producer run says out loud whether its own output
    satisfies the contract. It NEVER edits the manifest to make the
    verdict better; a producer that repaired its own findings would be
    reporting on a document nobody is going to ship.

    The export manifest is compared against an EMPTY import manifest, so
    the import-side and cross-side findings are expected here and are
    deliberately not folded into `export_clean`.
    """
    report = semantics_mod.compare_semantics(manifest, {}, contract)
    return {
        "export_findings": report["export_findings"],
        "export_clean": not report["export_findings"],
        "verdict_against_empty_import": report["verdict"],
        "why": (
            "export_clean means THIS document satisfies every export-side "
            "rule the contract declares. It does NOT mean semantic parity "
            "passes: that needs a Unity import manifest, which no .cs "
            "producer writes yet."),
    }


def write_manifest(path, manifest: dict) -> str:
    """Write the manifest as canonical JSON with LF endings.

    Returns the sha256 of exactly the bytes written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical_json(manifest).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def default_manifest_path(avatar_id: str, repo_root=None) -> Path:
    """Where `factory.avatar.parity` looks for this document.

    Reuses the existing `bridge.EVIDENCE_DIR` convention rather than
    inventing a second evidence root.
    """
    from factory.avatar import bridge as bridge_mod
    root = Path(repo_root or REPO_ROOT)
    return (root / bridge_mod.EVIDENCE_DIR / avatar_id
            / "blender-export-manifest.json")


def load_contract(avatar_id: str, repo_root=None) -> dict:
    return semantics_mod.load_contract(avatar_id, repo_root or REPO_ROOT)


# --------------------------------------------------------------------
# The Blender layer -- bpy is imported HERE, never at module scope
# --------------------------------------------------------------------

def _on_side(name: str, side: str) -> bool:
    """Does this bone / group name belong to `side`?

    Substring, not equality, and both conventions. Zyvrax names bones
    `RightHand...`; the procedural production_base body uses the
    dot-suffixed `Ring1.R`. A producer matching only one convention
    would silently measure nothing on the other character -- and
    measuring nothing is what this whole layer exists to stop.
    """
    return name.startswith(side) or name.endswith(f".{side[0]}") \
        or side in name


def survey_hand(armature, mesh, side: str, contract: dict) -> dict:
    """Measure one hand off a live Blender armature + mesh.

    MEASUREMENT RULES, stated so a reader can check them rather than
    trust them:

    * `ring_bones` -- armature bones on this side whose name contains a
      contract `hands.forbidden.bones` token.
    * `ring_vertex_groups` -- vertex groups on this side matching a
      `hands.forbidden.vertex_groups` token.
    * `ring_vertices` -- vertices carrying NON-ZERO weight in any of
      those groups. Zero-weight membership is not geometry.
    * `orphan_weight_groups` -- vertex groups with no bone of the same
      name. This is what catches geometry re-weighted onto the palm
      instead of deleted.
    * `digits_declared` -- digit chains present in the armature for this
      side, counted from the contract's own `hands.digits` names.
    * `digit_geometry_count` -- of those chains, how many carry at least
      one non-zero-weighted vertex. `digits_declared` can exceed this
      when a bone survived a mesh edit, so they are measured
      independently and the validator checks both.
    """
    import bpy  # noqa: F401  -- proves we are inside Blender

    tokens = forbidden_tokens(contract)
    bone_names = [b.name for b in armature.data.bones]
    group_names = [g.name for g in mesh.vertex_groups]

    ring_bones = sorted(n for n in bone_names
                        if _on_side(n, side)
                        and _matches(n, tokens["bones"]))
    ring_groups = sorted(n for n in group_names
                         if _on_side(n, side)
                         and _matches(n, tokens["vertex_groups"]))

    ring_indices = {g.index for g in mesh.vertex_groups
                    if g.name in ring_groups}
    ring_vertices = 0
    for vert in mesh.data.vertices:
        if any(i.group in ring_indices and i.weight > 0.0
               for i in vert.groups):
            ring_vertices += 1

    bone_set = set(bone_names)
    orphans = sorted(n for n in group_names if n not in bone_set)

    digits = (contract.get("hands") or {}).get("digits") or ()
    declared = 0
    with_geometry = 0
    for digit in digits:
        chain = [n for n in bone_names
                 if _on_side(n, side) and digit in n]
        if not chain:
            continue
        declared += 1
        indices = {g.index for g in mesh.vertex_groups
                   if g.name in chain}
        if indices and any(
                any(i.group in indices and i.weight > 0.0
                    for i in vert.groups)
                for vert in mesh.data.vertices):
            with_geometry += 1

    regions = sorted({r for r in tokens["geometry_regions"]
                      if any(r.split("-")[-1].lower() in n.lower()
                             for n in ring_groups)})

    return hand_block(
        digits_declared=declared,
        digit_geometry_count=with_geometry,
        ring_bones=ring_bones,
        ring_vertex_groups=ring_groups,
        ring_vertices=ring_vertices,
        orphan_weight_groups=orphans,
        geometry_regions=regions,
    )


def survey_skeleton(armature) -> dict:
    """Bone inventory off a live armature."""
    import bpy  # noqa: F401

    bones = sorted(b.name for b in armature.data.bones)
    return skeleton_block(bones=bones, bone_count=len(bones))


# --------------------------------------------------------------------
# B4 -- `hands.per_hand_assertions` gets a reader
# --------------------------------------------------------------------

#: Each contract-declared per-hand assertion, mapped to the hand-block
#: field whose value decides it.
#:
#: WHY THIS EXISTS. `hands.per_hand_assertions` names five assertions and
#: had ZERO readers anywhere in `factory/`, `unity/`, `tests/` or
#: `blender_scripts/` -- measured, 0 hits. That is worse than it sounds:
#: all five ARE in fact enforced, by `semantics.check_hand_digit_structure`,
#: but nothing connected the contract's names to the checks, so the
#: contract could have renamed or added an assertion and no code would
#: have noticed. The block looked enforced and was unverifiable.
#:
#: This reader closes the loop in the direction that matters: an
#: assertion the contract names and this table does not know about is
#: reported as UNENFORCED rather than silently passing.
PER_HAND_ASSERTIONS = {
    "no_ring_bones": "ring_bones",
    "no_ring_vertex_groups": "ring_vertex_groups",
    "no_ring_geometry": "ring_vertices",
    "no_orphan_ring_weights": "orphan_weight_groups",
    "digit_geometry_count_equals_contract": "digit_geometry_count",
}


def per_hand_assertion_status(hand: dict, contract: dict) -> dict:
    """Evaluate every `hands.per_hand_assertions` entry the contract names.

    Returns one row per DECLARED assertion, so an assertion this table
    cannot evaluate surfaces as `UNENFORCED` instead of vanishing.
    """
    declared = ((contract.get("hands") or {})
                .get("per_hand_assertions") or [])
    tokens = forbidden_tokens(contract)
    expected = expected_digit_count(contract)
    rows = {}
    for name in declared:
        field = PER_HAND_ASSERTIONS.get(name)
        if field is None:
            rows[name] = {
                "status": "UNENFORCED",
                "why": (f"the contract declares {name!r} and this "
                        f"producer has no rule that decides it; an "
                        f"assertion nothing evaluates is not passing"),
            }
            continue
        value = hand.get(field)
        if semantics_mod._is_missing(value) and value != 0 \
                and not isinstance(value, (list, tuple)):
            rows[name] = {
                "status": "UNMEASURED",
                "field": field,
                "why": f"{field!r} is {value!r}, which carries no evidence",
            }
            continue
        if name == "no_orphan_ring_weights":
            offending = [g for g in (value or [])
                         if _matches(g, tokens["vertex_groups"])]
            holds = not offending
            observed = offending
        elif name == "digit_geometry_count_equals_contract":
            holds = value == expected
            observed = value
        elif name == "no_ring_geometry":
            holds = not value
            observed = value
        else:
            holds = not value
            observed = value
        rows[name] = {
            "status": "PASS" if holds else "FAIL",
            "field": field,
            "observed": observed,
            "expected": expected if field == "digit_geometry_count"
            else "empty",
        }
    return rows


def joint_separation_mm(armature, left_bone: str, right_bone: str) -> float:
    """Euclidean distance between two bone HEADS, in millimetres.

    This is a JOINT measurement. It is not an acromion surface tape and
    must never be fed to one -- the contract names that substitution as
    the defect that collapsed the deltoid.
    """
    import bpy  # noqa: F401

    bones = armature.data.bones
    return float((bones[left_bone].head_local
                  - bones[right_bone].head_local).length) * 1000.0


__all__ = [
    "SCHEMA", "PRODUCER", "PRODUCER_VERSION", "UNMEASURED",
    "HAND_SIDES", "HAND_FIELDS", "MEASUREMENT_FIELDS", "BLOCKS",
    "ProducerError", "forbidden_tokens", "expected_digit_count",
    "hand_block", "measurement", "unmeasured_measurement",
    "skeleton_block", "build_export_manifest", "self_check",
    "write_manifest", "default_manifest_path", "load_contract",
    "survey_hand", "survey_skeleton", "joint_separation_mm",
]
