"""AF-R14 / Z9 -- the humanoid producer for `af-unity-import-manifest/1`.

`docs/r14/ZYVRAX-PLATFORM-MATRIX.md` section 3 records that **all 47
required Humanoid mappings are UNKNOWN until a producer exists**, and that
none does. `factory/avatar/semantics.py::compare_humanoid` has been able to
check them since lane `z-parity`; it has never had a document to check.
This module is that document's humanoid half.

WHAT IT READS, AND WHY THAT IS EVIDENCE RATHER THAN A DECLARATION
-----------------------------------------------------------------
The source is the Unity **assemble report**'s `humanoid` block --
`builds/_avatar/<id>/assemble[-<platform>]-report.json`, written by
`unity/bridge/Assemble.cs`. That block is produced INSIDE Unity, on the
instantiated scene hierarchy, after `AvatarBuilder.BuildHumanAvatar`. Each
`mapped[]` entry survived a real `Transform` lookup against the imported
hierarchy: a slot whose transform was absent, or whose name was ambiguous,
is DROPPED and an error recorded (`Assemble.cs:530-549`).

It is therefore never read from `manifests/<id>.json#/rig/human_bones`.
That list is a DECLARATION OF INTENT. A producer that copied it would
report the mapping somebody asked for, which is exactly the class of claim
this layer exists to stop -- see `check_humanoid_source`, which refuses a
block that did not come through Unity.

THE `humanName` TRAP, MEASURED
------------------------------
`HumanBone.humanName` is not the `HumanBodyBones` enum name: the enum is
`LeftThumbProximal`, the human name is `Left Thumb Proximal`
(`Assemble.cs:781-801`). `Assemble.cs:555-563` writes BOTH into every
`mapped[]` entry -- `human` (enum) and `unity_name` (spaced). The contract
lists `required_mappings` in the ENUM spelling, so `mapped_bones` MUST be
keyed by `human`.

The matrix says a producer keyed on `unity_name` "would report all 47
required mappings missing". Measured against the real Lord Zyvrax assemble
reports, **it reports 24 of 47 missing, not 47** -- because 23 required
slots (`Hips`, `Spine`, `Chest`, `Neck`, `Head` and the single-word limb
slots) spell identically in both vocabularies. That correction makes the
trap WORSE, not milder: a total wipe-out is instantly recognisable as a
vocabulary bug, whereas 24 named finger and limb slots reads like a genuine
rig defect. `human_name_trap_cost()` measures it rather than asserting it,
and `mapped_bones_from()` refuses the spaced field outright.

WHAT THE VALIDATOR ACTUALLY READS -- DERIVED, NOT TRANSCRIBED
-------------------------------------------------------------
`HUMANOID_FIELDS` was obtained by handing `compare_semantics` recording
proxies and forcing every branch of `compare_humanoid`, not by reading the
source by eye. The measured read-set is exactly:

    import.humanoid.animation_type
    import.humanoid.mapped_bones          <-- KEYS ONLY
    contract.unity_humanoid.required_mappings
    contract.unity_humanoid.intentionally_unmapped

`tests/unit/avatar/test_humanoid_facts.py` re-runs that derivation, so if
`semantics.py` ever starts reading a field this producer does not emit, the
suite fails instead of the producer silently going short.

**`mapped_bones` VALUES ARE NEVER READ.** `compare_humanoid` does
`set((humanoid.get("mapped_bones") or {}).keys())` and nothing else, and
`semantics._is_missing` is never applied to the humanoid family (the
contract declares no `_producer_requirements` for it). So
`{"Hips": None}`, `{"Hips": ""}` and `{"Hips": "UNMEASURED"}` all satisfy
the check. A key here is a claim nothing will audit, which is why
`mapped_bones_from()` refuses to emit a key whose transform name is empty
rather than trusting the validator to catch it.

TWO DEFECTS IN THE SHARED VALIDATOR, FOUND BY RUNNING IT
--------------------------------------------------------
Both are REPORTED, not fixed: `factory/avatar/semantics.py` is owned by
the completed lane `z-parity` and is outside this lane's owned paths.

* **An empty `hands` or `skeleton` block still certifies CURRENT.**
  Measured: an import manifest carrying a full humanoid block, valid
  measurements, and `hands: {}` / `skeleton: {}` returns
  `pass: True, verdict: CURRENT`, findings `[]`. `check_required_presence`
  fires only for a family whose contract block declares
  `_producer_requirements`, and `lord-zyvrax` declares one under
  `measurements` only. There is no top-level `required_blocks`, so
  `check_producer_blocks` returns `[]` as well. Absence of evidence
  therefore still passes for two of the four families. See
  `EMPTY_BLOCKS_STILL_CERTIFY_CURRENT`.

* **A scalar absence token crashes the comparison.** `_is_missing` and
  `check_producer_blocks` both treat the string `"UNMEASURED"` as a
  legitimate block-level absence, but three per-family checkers then call
  `.get` on it and raise `AttributeError` -- `semantics.py:381` (hands),
  `:432` (measurements), `:536` (skeleton). `compare_numeric_measurements`
  guards against exactly this and says why in its own comment; the three
  block-level readers do not.

Between them there is currently **no representation a producer can write
for "this block has no producer" that neither passes silently nor crashes
the validator.** That is why `produce()` has NO DEFAULT for the three
blocks it does not measure: a caller must state what it is passing, and
`self_check` reports `absences_nothing_will_report` -- the families that
carry no evidence AND generate no finding -- so a document that can
certify CURRENT on silence says so out loud.

NO BLENDER, AND NO UNITY EITHER
-------------------------------
Nothing here imports `bpy` at any depth. It needs a Unity RUN to have
happened; it does not need Unity to be running. The capacity-1 geometry
lease is held elsewhere and is not touched.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.avatar import semantics as semantics_mod  # noqa: E402
from factory.motion.contracts import canonical_json  # noqa: E402

#: Single source of truth -- taken from the validator, never restated.
SCHEMA = semantics_mod.IMPORT_SCHEMA

PRODUCER = "blender_scripts/authoring/lb_unity/humanoid_facts.py"
PRODUCER_VERSION = "z9-unity-humanoid-facts-1"

#: What this producer writes for a quantity it could not measure. One of
#: `semantics.MISSING_TOKENS`, so a validator that DOES check presence
#: treats it as an absence. Note the humanoid family has no presence
#: enforcement today (see `unread_contract_fields`), so this token
#: protects only against a future reader -- and against a human.
UNMEASURED = "UNMEASURED"

#: Every field `semantics.py` reads off the `humanoid` block. DERIVED BY
#: MEASUREMENT with a recording proxy, not transcribed from the source.
HUMANOID_FIELDS = ("animation_type", "mapped_bones")

#: Every field `semantics.py` reads off the contract's `unity_humanoid`
#: block. Same derivation. `animation_type` is NOT here: `compare_humanoid`
#: compares against the hardcoded literal `"Humanoid"`.
CONTRACT_HUMANOID_FIELDS = ("required_mappings", "intentionally_unmapped")

#: The assemble report field carrying the `HumanBodyBones` ENUM spelling.
#: This is the only legal key for `mapped_bones`.
ENUM_FIELD = "human"

#: The assemble report field carrying `HumanTrait.BoneName` -- the SPACED
#: spelling. Never a key. See `human_name_trap_cost`.
HUMAN_NAME_FIELD = "unity_name"

#: The imported `Transform` name the slot resolved to, and its full
#: hierarchy path. `bone` becomes the `mapped_bones` value; `path` is
#: carried separately as the disambiguation evidence.
BONE_FIELD = "bone"
PATH_FIELD = "path"

#: `Assemble.cs` writes its humanoid facts under this key.
ASSEMBLE_HUMANOID_KEY = "humanoid"
ASSEMBLE_MAPPED_KEY = "mapped"


class ProducerError(RuntimeError):
    """The producer was asked to record something it cannot stand behind."""


# --------------------------------------------------------------------
# Source discipline
# --------------------------------------------------------------------

def check_humanoid_source(source: dict) -> None:
    """Refuse a `humanoid` block that came from the avatar manifest.

    `manifests/<id>.json#/rig/human_bones` has the same `{human, bone}`
    shape as an assemble report's `mapped[]` entry, so the two are one
    careless line apart -- and they mean opposite things. The manifest
    says what somebody asked Unity to map. The assemble report says what
    Unity actually resolved against the imported hierarchy, with the
    unresolvable entries removed.

    The distinguishing evidence is `unity_name`: `Assemble.cs` writes it
    from the SDK's own `HumanTrait.BoneName` table, and the avatar
    manifest has no such field. A block whose entries carry no
    `unity_name` did not come through Unity.
    """
    entries = source.get(ASSEMBLE_MAPPED_KEY)
    if not isinstance(entries, list) or not entries:
        raise ProducerError(
            f"the source has no non-empty {ASSEMBLE_MAPPED_KEY!r} list; "
            f"there is nothing Unity resolved to report")
    without = [i for i, e in enumerate(entries)
               if not isinstance(e, dict) or not e.get(HUMAN_NAME_FIELD)]
    if without:
        raise ProducerError(
            f"{len(without)} of {len(entries)} mapped entries carry no "
            f"{HUMAN_NAME_FIELD!r}, which Assemble.cs writes from the SDK's "
            f"own HumanTrait.BoneName table -- this source did not come "
            f"through Unity. The avatar manifest's rig.human_bones has the "
            f"same {{human, bone}} shape and is a DECLARATION of what was "
            f"asked for, never evidence of what was mapped")


def load_assemble_report(path) -> dict:
    """Read one `assemble[-<platform>]-report.json`."""
    path = Path(path)
    if not path.is_file():
        raise ProducerError(
            f"no assemble report at {path}; a Unity assemble run has not "
            f"produced humanoid evidence for this platform")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ProducerError(f"{path} is not JSON: {exc}") from exc


def assemble_report_path(avatar_id: str, platform: str = "Windows",
                         repo_root=None) -> Path:
    """Where `factory.avatar` writes the assemble report for a platform.

    The suffix convention is `factory/avatar/cli.py:438` and
    `depgraph.py:1517`: the default platform has no suffix, every other
    platform is `-<lowercased platform>`.
    """
    from factory.avatar import bridge as bridge_mod
    root = Path(repo_root or REPO_ROOT)
    suffix = "" if platform.lower() == "windows" else f"-{platform.lower()}"
    return (root / bridge_mod.EVIDENCE_DIR / avatar_id
            / f"assemble{suffix}-report.json")


# --------------------------------------------------------------------
# The mapping -- keyed by the enum spelling, never the spaced one
# --------------------------------------------------------------------

def mapped_bones_from(entries, *, key_field: str = ENUM_FIELD) -> dict:
    """`{HumanBodyBones slot: imported Transform name}` from `mapped[]`.

    `key_field` exists so the humanName trap can be MEASURED by a test
    rather than asserted in prose. Passing `HUMAN_NAME_FIELD` is refused
    here and priced only by `human_name_trap_cost`, which builds the wrong
    mapping deliberately and reports what it costs.

    A duplicate slot raises. Unity maps one transform per human bone, so
    two entries for one slot means the source disagrees with itself, and
    silently collapsing them would pick a winner nobody chose.
    """
    if key_field == HUMAN_NAME_FIELD:
        raise ProducerError(
            f"{HUMAN_NAME_FIELD!r} is HumanTrait.BoneName -- the SPACED "
            f"spelling ('Left Thumb Proximal'). The contract's "
            f"required_mappings use the HumanBodyBones ENUM spelling "
            f"('LeftThumbProximal'), so keying on it silently reports "
            f"required slots missing. Use {ENUM_FIELD!r}")
    mapped = {}
    for index, entry in enumerate(entries or ()):
        if not isinstance(entry, dict):
            raise ProducerError(
                f"mapped[{index}] is {type(entry).__name__}, not an object")
        slot = entry.get(key_field)
        bone = entry.get(BONE_FIELD)
        if not slot:
            raise ProducerError(
                f"mapped[{index}] carries no {key_field!r}; a humanoid slot "
                f"this producer cannot name must never be invented")
        if not bone:
            raise ProducerError(
                f"humanoid slot {slot!r} carries no {BONE_FIELD!r}. "
                f"compare_humanoid reads mapped_bones KEYS ONLY and never "
                f"the value, so an empty transform name would pass the "
                f"validator unnoticed -- it is refused here instead")
        if slot in mapped:
            raise ProducerError(
                f"humanoid slot {slot!r} appears twice in the source "
                f"({mapped[slot]!r} and {bone!r}); Unity maps one transform "
                f"per human bone, so the source disagrees with itself")
        mapped[slot] = bone
    return mapped


def mapped_bone_paths(entries) -> dict:
    """`{slot: full hierarchy path}` -- the disambiguation evidence.

    Not read by `semantics.py`. Carried because the duplicated-bone-name
    trap (`Assemble.cs:8-17`) is resolved by a rename declared in the
    avatar manifest, and the path is the only field that shows WHICH
    transform a slot actually landed on.
    """
    return {e[ENUM_FIELD]: e.get(PATH_FIELD, UNMEASURED)
            for e in (entries or ())
            if isinstance(e, dict) and e.get(ENUM_FIELD)}


def human_name_trap_cost(entries, contract: dict) -> dict:
    """Price the humanName trap against THIS rig, by measurement.

    Builds the mapping the wrong way -- keyed on the spaced
    `HumanTrait.BoneName` -- and reports how many contract-required slots
    would then read missing, and which. The matrix predicts all 47. The
    real answer for Lord Zyvrax is 24, because 23 required slots spell
    identically in both vocabularies.
    """
    required = list((contract.get("unity_humanoid") or {})
                    .get("required_mappings") or ())
    correct = mapped_bones_from(entries)
    wrong = {}
    for entry in entries or ():
        name = entry.get(HUMAN_NAME_FIELD)
        if name:
            wrong[name] = entry.get(BONE_FIELD)
    missing = [slot for slot in required if slot not in wrong]
    identical = sorted(s for s in required if s in correct and s in wrong)
    return {
        "required_count": len(required),
        "missing_if_keyed_by_human_name": len(missing),
        "missing_slots": missing,
        "spelled_identically_in_both_vocabularies": identical,
        "identical_count": len(identical),
        "why_this_is_worse_than_the_matrix_says": (
            "the matrix predicts all 47 missing. Measured, it is "
            f"{len(missing)} of {len(required)}: {len(identical)} slots "
            "spell the same in both vocabularies. A total wipe-out is "
            "recognisable as a vocabulary bug; a partial one reads like a "
            "genuine rig defect and gets investigated as one"),
    }


# --------------------------------------------------------------------
# The humanoid block
# --------------------------------------------------------------------

def humanoid_block(*, animation_type, mapped_bones, bone_paths=None,
                   avatar_is_valid=None, avatar_is_human=None,
                   animator_is_human=None, built_from=None,
                   source_report=None, source_report_sha256=None,
                   assemble_result=None, transform_count=None) -> dict:
    """One `humanoid` block. The two read fields are required arguments.

    There is no default for `animation_type` or `mapped_bones`, for the
    same reason `export_manifest.hand_block` has none: a builder that
    fills in a plausible value for the field a caller did not measure is
    the cheapest possible false green. A caller with no evidence passes
    `UNMEASURED` and `{}` explicitly, and the comparison fails.
    """
    block = {
        "animation_type": animation_type,
        "mapped_bones": dict(mapped_bones or {}),
    }
    extras = {
        "mapped_bone_paths": dict(bone_paths) if bone_paths else None,
        "mapped_count": (len(mapped_bones) if isinstance(mapped_bones, dict)
                         else None),
        "avatar_is_valid": avatar_is_valid,
        "avatar_is_human": avatar_is_human,
        "animator_is_human": animator_is_human,
        "built_from": built_from,
        "assemble_result": assemble_result,
        "source_report": source_report,
        "source_report_sha256": source_report_sha256,
        "transform_count": transform_count,
    }
    block.update({k: v for k, v in extras.items() if v is not None})
    return block


def humanoid_block_from_assemble(report: dict, *, source_report=None,
                                 source_report_sha256=None) -> dict:
    """Translate one assemble report's humanoid facts into the block.

    `animation_type` is taken VERBATIM, or `UNMEASURED` when the key is
    absent. Absence is not neutral here and is not smoothed over:
    `Assemble.cs:578-580` returns early with `mapped` and no
    `animation_type` when an error fired before `BuildHumanAvatar`, so a
    missing key means the Humanoid was never built. `UNMEASURED` fails
    `compare_humanoid`'s `!= "Humanoid"`, which is the correct direction.

    `transform_count` carries `humanoid.skeleton_bones` under a name that
    says what it is. See `SKELETON_BONES_IS_NOT_A_BONE_COUNT`.
    """
    facts = (report or {}).get(ASSEMBLE_HUMANOID_KEY)
    if not isinstance(facts, dict) or not facts:
        raise ProducerError(
            f"the assemble report carries no {ASSEMBLE_HUMANOID_KEY!r} "
            f"block; there is no humanoid evidence to translate. An "
            f"absent block is never an empty mapping")
    check_humanoid_source(facts)
    entries = facts.get(ASSEMBLE_MAPPED_KEY)
    return humanoid_block(
        animation_type=facts.get("animation_type", UNMEASURED),
        mapped_bones=mapped_bones_from(entries),
        bone_paths=mapped_bone_paths(entries),
        avatar_is_valid=facts.get("avatar_is_valid"),
        avatar_is_human=facts.get("avatar_is_human"),
        animator_is_human=facts.get("animator_is_human"),
        built_from=facts.get("built_from"),
        assemble_result=(report or {}).get("result"),
        source_report=source_report,
        source_report_sha256=source_report_sha256,
        transform_count=facts.get("skeleton_bones"),
    )


#: Why `humanoid.skeleton_bones` is NOT fed to `skeleton.bone_count`.
SKELETON_BONES_IS_NOT_A_BONE_COUNT = (
    "Assemble.cs:503 takes `root.GetComponentsInChildren<Transform>(true)` "
    "-- EVERY transform under the avatar root, mesh objects included -- and "
    "reports its length as `skeleton_bones`. Measured on Lord Zyvrax it is "
    "67 on Windows and 62 on Android, while the armature carries 59 bones. "
    "The two platforms differ because the Quest scene has fewer mesh "
    "objects, not fewer bones. `compare_skeleton` compares "
    "`skeleton.bone_count` against the contract's `core_bone_count`, which "
    "is null today and which lane Z1-B is expected to restore; feeding it "
    "this number would make that check fire falsely the day it goes live.")


# --------------------------------------------------------------------
# The audit -- one row per contract slot, decided, never inferred
# --------------------------------------------------------------------

def mapping_audit(humanoid: dict, contract: dict) -> dict:
    """Decide every slot the contract names, and name the ones it does not.

    `compare_humanoid` returns two aggregate findings. This returns one
    row per slot, so a reader learns WHICH slot rather than only that
    something is wrong -- and so the slots in NEITHER contract list are
    visible rather than silently unconstrained.
    """
    uh = contract.get("unity_humanoid") or {}
    required = list(uh.get("required_mappings") or ())
    unmapped = list(uh.get("intentionally_unmapped") or ())
    mapped = dict(humanoid.get("mapped_bones") or {})

    rows = {}
    for slot in required:
        present = slot in mapped
        rows[slot] = {
            "contract": "required",
            "status": "MAPPED" if present else "MISSING",
            "bone": mapped.get(slot) if present else None,
        }
    for slot in unmapped:
        present = slot in mapped
        rows[slot] = {
            "contract": "intentionally_unmapped",
            "status": "VIOLATED" if present else "ABSENT_AS_REQUIRED",
            "bone": mapped.get(slot) if present else None,
        }
    unconstrained = sorted(set(mapped) - set(required) - set(unmapped))
    for slot in unconstrained:
        rows[slot] = {
            "contract": "not declared in either list",
            "status": "UNCONSTRAINED",
            "bone": mapped[slot],
            "why": (
                "compare_humanoid checks required-subset-of-mapped and "
                "unmapped-disjoint-from-mapped. A slot in neither list is "
                "unconstrained in BOTH directions: dropping it violates "
                "nothing. See the contract's own required_mappings_gap"),
        }
    return {
        "slots": rows,
        "required_total": len(required),
        "required_mapped": sum(1 for s in required if s in mapped),
        "required_missing": sorted(s for s in required if s not in mapped),
        "intentionally_unmapped_total": len(unmapped),
        "intentionally_unmapped_violated": sorted(
            s for s in unmapped if s in mapped),
        "unconstrained": unconstrained,
        "mapped_total": len(mapped),
    }


# --------------------------------------------------------------------
# Contract fields the validator never reads
# --------------------------------------------------------------------

#: Each `unity_humanoid` key the contract declares, with the measured
#: disposition. A field is REPORTED here rather than emitted silently:
#: emitting a block for a rule nothing enforces is how a contract keeps
#: looking enforced while being decorative.
UNREAD_CONTRACT_FIELDS = {
    "animation_type": (
        "NEVER READ. compare_humanoid compares against the hardcoded "
        "literal 'Humanoid', not this field. Same value today, so benign "
        "-- but a contract that changed it would be ignored, and this "
        "producer emits the value it MEASURED, so the two could silently "
        "disagree"),
    "muscle_groups": (
        "NEVER READ, and unreadable. 46 muscle names with no value and no "
        "tolerance for any of them, so there is nothing to compare an "
        "import against. This producer does NOT emit a muscle block: a "
        "block written against an unenforceable declaration is a false "
        "green wearing a check's clothes. The assemble report's "
        "rig_pose.rest_arm_muscles carries 6 real measured muscle values, "
        "which is 6 of the 46 and is not the contract's set"),
    "muscle_groups_status": (
        "NOT A RULE. Lane Z6's recorded disposition of muscle_groups. "
        "Correctly has no reader"),
    "required_mappings_gap": (
        "NOT A RULE. Lane Z1-E's recorded finding that UpperChest and Jaw "
        "are in neither list. This producer reports them as UNCONSTRAINED "
        "in mapping_audit rather than treating the annotation as a check"),
}

#: Contract fields OUTSIDE `unity_humanoid` that bear on the humanoid
#: path and have no reader. `skeleton.rest_pose` is the one that matters:
#: Unity trusts whatever the rig rests in as the T-pose, so the tolerance
#: is load-bearing and is enforced only on the C# side.
UNREAD_ADJACENT_FIELDS = {
    "skeleton.rest_pose": (
        "NEVER READ by factory/. Enforced only by RigPose.cs, which uses "
        "its own literals"),
    "skeleton.rest_pose_tolerance_deg": (
        "NEVER READ by factory/. RigPose.cs:62 holds RestArmToleranceDeg = "
        "5.0f independently. Two numbers, one meaning, no link. They agree "
        "today by coincidence and can drift silently; rest_pose_agreement() "
        "makes the divergence visible in the produced document"),
}


def unread_contract_fields(contract: dict) -> dict:
    """Every declared `unity_humanoid` key, split by whether it is read.

    Derived against `CONTRACT_HUMANOID_FIELDS`, which was measured. A key
    the contract gains and this table does not know about is reported as
    `UNDECLARED_DISPOSITION` rather than quietly counted as read.
    """
    declared = sorted((contract.get("unity_humanoid") or {}).keys())
    rows = {}
    for key in declared:
        if key in CONTRACT_HUMANOID_FIELDS:
            rows[key] = {"read_by_validator": True,
                         "where": "semantics.compare_humanoid"}
            continue
        why = UNREAD_CONTRACT_FIELDS.get(key)
        rows[key] = {
            "read_by_validator": False,
            "why": why or ("UNDECLARED_DISPOSITION -- the contract declares "
                           "this key and this producer has no recorded "
                           "disposition for it; it is not read, and nobody "
                           "has said whether that is intended"),
        }
    rows.update({
        key: {"read_by_validator": False, "why": why}
        for key, why in UNREAD_ADJACENT_FIELDS.items()
    })
    return {
        "declared_in_unity_humanoid": declared,
        "read_by_validator": [k for k in declared
                              if k in CONTRACT_HUMANOID_FIELDS],
        "fields": rows,
    }


def rest_pose_agreement(report: dict, contract: dict) -> dict:
    """Compare the contract's rest-pose tolerance with Unity's own literal.

    REPORTED, NOT ENFORCED. Wiring a refusal is a change to a shared gate
    and belongs to the Lead. What this removes is the ability for the two
    numbers to drift without anybody being able to see it.
    """
    skeleton = contract.get("skeleton") or {}
    pose = (report or {}).get("rig_pose") or {}
    contract_tol = skeleton.get("rest_pose_tolerance_deg")
    unity_tol = pose.get("rest_arm_tolerance_deg")
    return {
        "contract_rest_pose": skeleton.get("rest_pose"),
        "contract_rest_pose_tolerance_deg": contract_tol,
        "unity_rest_arm_tolerance_deg": unity_tol,
        "unity_rest_is_t_pose": pose.get("rest_is_t_pose"),
        "unity_rest_upper_arm_worst_deg": pose.get("rest_upper_arm_worst_deg"),
        "unity_rest_twist_tolerance": pose.get("rest_twist_tolerance"),
        "tolerances_agree": (
            contract_tol is not None and unity_tol is not None
            and float(contract_tol) == float(unity_tol)),
        "enforced_by": "unity/bridge/RigPose.cs only",
        "why": (
            "the contract field has no reader anywhere in factory/, unity/ "
            "or tests/. This row is an observation that makes a divergence "
            "visible; it is not a gate and must never be read as one"),
    }


# --------------------------------------------------------------------
# Assembling the document
# --------------------------------------------------------------------

def build_import_manifest(*, generation, humanoid, hands, measurements,
                          skeleton, platform=None, produced_utc=None,
                          unread_fields=None, rest_pose=None, audit=None,
                          notes=None) -> dict:
    """Assemble one `af-unity-import-manifest/1`.

    `hands`, `measurements` and `skeleton` are REQUIRED arguments and this
    lane does not produce them -- lane Z6 specified how Unity must measure
    them and no C# writes them yet. A caller with no evidence for a block
    passes `UNMEASURED`, which fails; it must never omit the argument and
    get an innocent `{}`, because an empty block generates no findings at
    all and that is precisely how a run that measured nothing certifies as
    CURRENT.
    """
    manifest = {
        "schema": SCHEMA,
        "producer": PRODUCER,
        "producer_version": PRODUCER_VERSION,
        "generation": generation,
        "humanoid": dict(humanoid or {}),
        "hands": hands,
        "measurements": measurements,
        "skeleton": skeleton,
    }
    if platform is not None:
        manifest["platform"] = platform
    if produced_utc is not None:
        manifest["produced_utc"] = produced_utc
    if audit is not None:
        manifest["_humanoid_audit"] = audit
    if unread_fields is not None:
        manifest["_unread_contract_fields"] = unread_fields
    if rest_pose is not None:
        manifest["_rest_pose_agreement"] = rest_pose
    if notes is not None:
        manifest["notes"] = notes
    return manifest


#: The families `compare_semantics` evaluates. This lane produces one.
FAMILIES = ("humanoid", "hands", "measurements", "skeleton")

#: REPORTED DEFECT in the shared validator. Measured, not theorised.
EMPTY_BLOCKS_STILL_CERTIFY_CURRENT = (
    "An import manifest with a full humanoid block, valid measurements and "
    "`hands: {}` / `skeleton: {}` returns pass=True, verdict=CURRENT, "
    "findings=[]. `check_required_presence` fires only for a family whose "
    "contract block declares `_producer_requirements`, and lord-zyvrax "
    "declares one under `measurements` only; there is no top-level "
    "`required_blocks`, so `check_producer_blocks` returns [] too. Absence "
    "of evidence still PASSES for the hands and skeleton families. The "
    "remedy is a contract change -- a top-level "
    "`_producer_requirements.required_blocks` naming all four blocks, and "
    "per-family blocks for `hands` and `skeleton` -- NOT a code change, and "
    "contracts/ is outside this lane's owned paths.")

#: REPORTED DEFECT in the shared validator. Measured, not theorised.
A_SCALAR_ABSENCE_TOKEN_CRASHES_THE_COMPARISON = (
    "`semantics._is_missing('UNMEASURED')` is True and "
    "`check_producer_blocks` treats a scalar token as a legitimate "
    "block-level absence, but `check_export_hands` (semantics.py:381), "
    "`check_measurement_semantics` (:432) and `compare_skeleton` (:536) "
    "each call `.get` on the block and raise AttributeError. "
    "`compare_numeric_measurements` guards against exactly this class of "
    "input and says why in its own comment; these three do not. So there "
    "is no value a producer can write for `hands` that neither passes "
    "silently nor takes the whole report down.")


def absent_blocks(manifest: dict) -> list:
    """Which families of THIS document carry no evidence.

    Reported in the document itself, because the validator will not
    report two of them -- see `EMPTY_BLOCKS_STILL_CERTIFY_CURRENT`.
    """
    return [family for family in FAMILIES
            if semantics_mod._is_missing(manifest.get(family))]


#: The IMPORT-SIDE check the validator runs for each family, so a
#: producer can ask "would anything notice if I left this out?" without
#: fabricating an export manifest to compare against. Comparing an
#: import against an empty export answers a different question -- the
#: export side then fails on its own account and masks the answer.
def _import_side_findings(family: str, manifest: dict,
                          contract: dict) -> list:
    if family == "humanoid":
        return semantics_mod.compare_humanoid(manifest, contract)
    if family == "hands":
        return semantics_mod.check_import_hands(manifest, contract)
    if family == "measurements":
        return semantics_mod.check_measurement_semantics(
            manifest.get("measurements"), contract, "import")
    if family == "skeleton":
        return semantics_mod.compare_skeleton({}, manifest, contract)
    raise ProducerError(f"no import-side check known for {family!r}")


def unreported_absences(manifest: dict, contract: dict) -> list:
    """Absent families that the validator's import side says NOTHING about.

    This is the measurement behind `EMPTY_BLOCKS_STILL_CERTIFY_CURRENT`,
    taken against the real contract rather than asserted. A family listed
    here carries no evidence AND generates no finding, so it cannot
    contribute to a FAIL and the document can certify CURRENT on it.
    """
    unreported = []
    for family in absent_blocks(manifest):
        try:
            findings = _import_side_findings(family, manifest, contract)
        except Exception:  # noqa: BLE001 -- a crash is not silence
            continue
        if not findings:
            unreported.append(family)
    return unreported


def humanoid_findings(manifest: dict, contract: dict) -> list:
    """Run the REAL validator's humanoid check over what we would write."""
    return semantics_mod.compare_humanoid(manifest, contract)


def self_check(manifest: dict, contract: dict) -> dict:
    """Report this document's own verdict. Never repair it.

    A producer that edited its findings away would be reporting on a
    document nobody is going to ship.

    `unreported_absences` is measured as well as the humanoid findings,
    because a document with empty `hands` and `skeleton` blocks certifies
    CURRENT and a producer that reported only its own family would leave
    that invisible.

    The full comparison is ALSO run, against an empty export manifest, and
    is labelled as such: it answers "does this pair pass", which is not
    the same question, because the fabricated export fails on its own
    account and would mask an import-side silence.
    """
    findings = humanoid_findings(manifest, contract)
    missing = absent_blocks(manifest)
    unreported = unreported_absences(manifest, contract)
    try:
        full = semantics_mod.compare_semantics(
            {"schema": semantics_mod.EXPORT_SCHEMA}, manifest, contract)
        verdict, full_findings, crashed = (
            full["verdict"], full["findings"], None)
    except Exception as exc:  # noqa: BLE001 -- the crash IS the finding
        verdict, full_findings = "UNEVALUABLE", []
        crashed = f"{type(exc).__name__}: {exc}"
    return {
        "humanoid_findings": findings,
        "humanoid_clean": not findings,
        "blocks_with_no_evidence": missing,
        "absences_nothing_will_report": unreported,
        "verdict_against_empty_export": verdict,
        "findings_against_empty_export": full_findings,
        "comparison_crashed": crashed,
        "why": (
            "humanoid_clean means the mapping satisfies compare_humanoid. "
            "It does NOT mean semantic parity passes: compare_semantics "
            "evaluates four families and this lane produces one. Every "
            "family in absences_nothing_will_report carries no evidence "
            "AND generates no finding, so it cannot contribute to a FAIL "
            "and the document can certify CURRENT on it -- see "
            "EMPTY_BLOCKS_STILL_CERTIFY_CURRENT. Never read that CURRENT "
            "as parity"),
    }


def write_manifest(path, manifest: dict) -> str:
    """Write canonical JSON with LF endings; return the sha256 written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical_json(manifest).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def default_manifest_path(avatar_id: str, platform=None,
                          repo_root=None) -> Path:
    """Where lane Z6 put the other half of this pair.

    Z6 wrote `blender-export-manifest.json` with no platform in the name,
    because a Blender export is one document. A Unity import is NOT: the
    Windows and Android scenes are assembled separately and produce
    different transform counts, so a single filename would let one
    platform's evidence silently stand in for the other's.
    """
    from factory.avatar import bridge as bridge_mod
    root = Path(repo_root or REPO_ROOT)
    suffix = ""
    if platform and platform.lower() != "windows":
        suffix = f"-{platform.lower()}"
    return (root / bridge_mod.EVIDENCE_DIR / avatar_id
            / f"unity-import-manifest{suffix}.json")


def load_contract(avatar_id: str, repo_root=None) -> dict:
    return semantics_mod.load_contract(avatar_id, repo_root or REPO_ROOT)


def produce(avatar_id: str, *, generation, hands, measurements, skeleton,
            platform="Windows", repo_root=None, assemble_path=None,
            contract=None) -> dict:
    """End to end: assemble report on disk -> import manifest + audit.

    Returns the manifest and its audit and writes NOTHING. The caller
    decides where the document lands, so a producer run can be inspected
    before it becomes evidence.

    `hands`, `measurements` and `skeleton` are REQUIRED and have no
    default, deliberately. This lane produces the humanoid family only,
    and the two shared-validator defects recorded in the module docstring
    mean neither candidate default is safe: `{}` reads CURRENT for the
    hands and skeleton families, and a scalar `UNMEASURED` raises
    `AttributeError` inside the validator. A caller must therefore state
    what it is passing, and `self_check` reports the full-comparison
    verdict so a false CURRENT is visible in the artifact.
    """
    root = Path(repo_root or REPO_ROOT)
    contract = contract or load_contract(avatar_id, root)
    path = Path(assemble_path) if assemble_path else assemble_report_path(
        avatar_id, platform, root)
    report = load_assemble_report(path)
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    humanoid = humanoid_block_from_assemble(
        report, source_report=path.as_posix(), source_report_sha256=sha)
    entries = (report.get(ASSEMBLE_HUMANOID_KEY) or {}).get(
        ASSEMBLE_MAPPED_KEY)
    audit = mapping_audit(humanoid, contract)
    manifest = build_import_manifest(
        generation=generation,
        humanoid=humanoid,
        hands=hands,
        measurements=measurements,
        skeleton=skeleton,
        platform=platform,
        audit=audit,
        unread_fields=unread_contract_fields(contract),
        rest_pose=rest_pose_agreement(report, contract),
        notes=("humanoid half only. hands / measurements / skeleton have "
               "no producer; lane Z6 specified how Unity must measure "
               "them"))
    manifest["_unproduced_blocks"] = {
        "produced_by_this_lane": ["humanoid"],
        "no_producer": [f for f in FAMILIES if f != "humanoid"],
        "spec": "docs/r14/ZYVRAX-SEMANTICS-PRODUCER.md section 7",
        "warning": EMPTY_BLOCKS_STILL_CERTIFY_CURRENT,
    }
    return {
        "manifest": manifest,
        "audit": audit,
        "self_check": self_check(manifest, contract),
        "trap_cost": human_name_trap_cost(entries, contract),
        "assemble_report": path.as_posix(),
        "assemble_report_sha256": sha,
        "assemble_result": report.get("result"),
        "assembled_utc": report.get("generated_utc"),
    }


__all__ = [
    "SCHEMA", "PRODUCER", "PRODUCER_VERSION", "UNMEASURED",
    "HUMANOID_FIELDS", "CONTRACT_HUMANOID_FIELDS",
    "ENUM_FIELD", "HUMAN_NAME_FIELD", "BONE_FIELD", "PATH_FIELD",
    "ASSEMBLE_HUMANOID_KEY", "ASSEMBLE_MAPPED_KEY", "FAMILIES",
    "SKELETON_BONES_IS_NOT_A_BONE_COUNT",
    "EMPTY_BLOCKS_STILL_CERTIFY_CURRENT",
    "A_SCALAR_ABSENCE_TOKEN_CRASHES_THE_COMPARISON", "absent_blocks",
    "unreported_absences",
    "UNREAD_CONTRACT_FIELDS", "UNREAD_ADJACENT_FIELDS",
    "ProducerError", "check_humanoid_source", "load_assemble_report",
    "assemble_report_path", "mapped_bones_from", "mapped_bone_paths",
    "human_name_trap_cost", "humanoid_block",
    "humanoid_block_from_assemble", "mapping_audit",
    "unread_contract_fields", "rest_pose_agreement",
    "build_import_manifest", "humanoid_findings", "self_check",
    "write_manifest", "default_manifest_path", "load_contract",
    "produce",
]
