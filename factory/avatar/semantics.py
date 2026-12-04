"""Blender ↔ Unity semantic parity — meaning, not bytes.

    parity.check_unity_import() proves the right FILE arrived.
    This module proves Unity INTERPRETED that file the way Blender
    meant: skeleton hierarchy, hand digit structure, measurement
    landmarks, humanoid mapping, and pose equivalence.

WHY A SEPARATE MODULE. factory/avatar/parity.py is frozen for this
lane. The semantic link (`unity_semantics`) joins the existing
CURRENT / STALE / BROKEN / UNPROVEN / ABSENT vocabulary without
forking it or inventing a second status enum.

A Blender PASS with a Unity FAIL is BLENDER_UNITY_PARITY_FAIL.

ABSENCE OF EVIDENCE IS FAILURE. Every check below iterated only what a
producer SUPPLIED, so a producer that supplied nothing violated nothing:
an export of `{schema, generation}` against an import carrying only a
humanoid block returned `pass: True, verdict: CURRENT, findings: []`.
Three of the four families were silent on absent blocks; only the
humanoid family failed closed, and only because `required_mappings`
happens to be non-empty. See `check_required_presence` — presence is now
demanded FROM THE CONTRACT, so a contract that has not adopted
`_producer_requirements` behaves exactly as it did before and a new
avatar is never blocked by a rule its contract has not adopted.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from factory.avatar import parity as parity_mod
from factory.motion.contracts import ContractError, canonical_json, digest

SCHEMA = "af-avatar-parity-contract/1"
EXPORT_SCHEMA = "af-blender-export-manifest/1"
IMPORT_SCHEMA = "af-unity-import-manifest/1"

CONTRACT_DIR = Path("contracts") / "avatar-parity"

#: The semantic link name. Joins parity.LINKS conceptually; parity.py
#: itself is frozen so the chain wiring is a Lead integration step.
SEMANTIC_LINK = "unity_semantics"

BLENDER_UNITY_PARITY_FAIL = "BLENDER_UNITY_PARITY_FAIL"

#: Re-export parity vocabulary — one enum, no fork.
CURRENT = parity_mod.CURRENT
STALE = parity_mod.STALE
BROKEN = parity_mod.BROKEN
UNPROVEN = parity_mod.UNPROVEN
ABSENT = parity_mod.ABSENT
_link = parity_mod._link


class SemanticsError(ContractError):
    """A semantic contract or manifest that cannot be trusted."""


def contract_path(repo_root, avatar_id: str) -> Path:
    return Path(repo_root) / CONTRACT_DIR / f"{avatar_id}.json"


def load_contract(avatar_id, repo_root, path=None) -> dict:
    """Read and return one avatar-parity contract."""
    repo_root = Path(repo_root)
    path = Path(path) if path else contract_path(repo_root, avatar_id)
    if not path.is_file():
        raise SemanticsError(
            f"no avatar-parity contract at {path}", path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SemanticsError(f"cannot read {path}: {exc}", path) from exc
    except ValueError as exc:
        raise SemanticsError(f"{path} is not JSON: {exc}", path) from exc
    problems = _check_contract_shape(data)
    if avatar_id and data.get("avatar_id") != avatar_id:
        problems.append(
            f"contract declares avatar_id {data.get('avatar_id')!r} "
            f"but was loaded as {avatar_id!r}")
    if problems:
        raise SemanticsError(
            f"{path} is not a coherent avatar-parity contract",
            path, problems)
    return data


def _check_contract_shape(contract: dict) -> list:
    problems = []
    if contract.get("schema") != SCHEMA:
        problems.append(
            f"schema must be {SCHEMA!r}, not {contract.get('schema')!r}")
    for key in ("avatar_id", "hands", "measurements", "coordinate_system"):
        if key not in contract:
            problems.append(f"missing required key {key!r}")
    hands = contract.get("hands") or {}
    if hands.get("digit_count") != 4:
        problems.append(
            f"hands.digit_count must be 4 for this lane, not "
            f"{hands.get('digit_count')!r}")
    return problems


def _ring_names(prefix: str, side: str) -> list:
    return [f"{prefix}.{side}", f"{prefix}{side}"]


def _forbidden_ring_tokens(contract: dict) -> list:
    forbidden = (contract.get("hands") or {}).get("forbidden") or {}
    tokens = list(forbidden.get("bones") or [])
    tokens.extend(forbidden.get("vertex_groups") or [])
    return tokens


# --------------------------------------------------------------------
# Producer presence — absence of evidence is failure
# --------------------------------------------------------------------

#: The key a contract block uses to declare what a producer MUST supply.
#: Its presence is what opts a family in; its absence leaves that family
#: behaving exactly as it did before this module enforced anything.
REQUIREMENTS_KEY = "_producer_requirements"

#: What a PRODUCER reports it actually used, and what the CONTRACT
#: declares the quantity to mean. They are different things and are
#: deliberately not merged — see `check_measurement_semantics`.
PRODUCER_LANDMARK_FIELD = "landmark_used"
CONTRACT_LANDMARK_FIELD = "landmark"

#: Strings a producer may legitimately write that carry NO evidence.
#: `UNMEASURED` and `UNSOURCED` are this repo's own vocabulary and the
#: contract states the rule outright: "status UNMEASURED never satisfies
#: a required measurement." A required field holding one of these is
#: missing, not supplied — treating it as supplied is how a run that
#: measured nothing certifies as CURRENT.
MISSING_TOKENS = frozenset({
    "",
    "UNMEASURED",
    "UNSOURCED",
    "UNPROVEN",
    "UNKNOWN",
    "ABSENT",
    "NOT_APPLICABLE",
    "N/A",
    "TBD",
    "NONE",
    "NULL",
})


def _is_missing(value) -> bool:
    """Is this producer value an absence dressed as a value?

    `None` and the empty containers are absences. So is any of the
    repo's own no-evidence tokens, in any case, however padded. A
    numeric zero is NOT missing: 0 ring vertices is a measurement.
    """
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().upper() in MISSING_TOKENS
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) == 0
    return False


def producer_requirements(contract: dict, family: str | None = None) -> dict:
    """The `_producer_requirements` block for one contract family.

    `family=None` reads the contract's top level. Returns `{}` when the
    contract has not adopted the rule, which is what preserves backward
    compatibility: no block, no enforcement, no behaviour change.
    """
    block = contract if family is None else (contract.get(family) or {})
    if not isinstance(block, dict):
        return {}
    reqs = block.get(REQUIREMENTS_KEY)
    return reqs if isinstance(reqs, dict) else {}


def _requirement_list(reqs: dict, *keys) -> list:
    """First non-empty list among `keys`.

    The live contract names its measurement-specific keys
    (`required_measurements`, `required_fields_per_measurement`); the
    generic keys (`required_entries`, `required_fields_per_entry`) let
    the same mechanism serve the hands and skeleton families without a
    second code path. The contract chooses the vocabulary; this module
    hardcodes no family's requirements.
    """
    for key in keys:
        value = reqs.get(key)
        if isinstance(value, (list, tuple)) and value:
            return [v for v in value if isinstance(v, str)]
    return []


def _applies_to_side(reqs: dict, side: str | None) -> bool:
    """May a contract scope a requirement to one side of the pipeline?

    Default is BOTH. A Unity import manifest is as much a producer as a
    Blender export manifest, and `compare_numeric_measurements` already
    expects both sides to carry measurements. `sides` exists so the Lead
    can narrow that from the contract rather than by editing code.
    """
    sides = reqs.get("sides")
    if not isinstance(sides, (list, tuple)) or not sides:
        return True
    return side is None or side in sides


def check_required_presence(supplied, contract: dict, family: str,
                            side: str | None = None) -> list:
    """Assert what the CONTRACT requires a producer to have supplied.

    This is the fix for `absence of evidence PASSES`. Every other check
    in this module iterates the producer's own keys, so a producer that
    supplies nothing generates nothing. This one iterates the
    CONTRACT's `_producer_requirements` and reports what is missing.

    Vocabulary, all optional, all read off the contract:

        required_entries / required_measurements
            entries that must be present in this family's block
        required_fields_per_entry / required_fields_per_measurement
            fields every one of those entries must carry
        required_fields
            fields the family BLOCK itself must carry (skeleton's
            `bone_count`/`bones` are block-level, not per-entry)
        sides
            restrict to "export" and/or "import"; default both

    A contract with no block for this family returns `[]` — unchanged.
    """
    reqs = producer_requirements(contract, family)
    if not reqs or not _applies_to_side(reqs, side):
        return []

    findings = []
    supplied = supplied if isinstance(supplied, dict) else {}
    where = f"{side} " if side else ""

    for field in _requirement_list(reqs, "required_fields"):
        if _is_missing(supplied.get(field)):
            findings.append(
                f"{family}: required field {field!r} is missing or "
                f"unmeasured in the {where}producer output -- absence of "
                f"evidence is FAILURE, never PASS")

    entry_fields = _requirement_list(
        reqs, "required_fields_per_entry",
        "required_fields_per_measurement")

    for name in _requirement_list(reqs, "required_entries",
                                  "required_measurements"):
        entry = supplied.get(name)
        if _is_missing(entry):
            findings.append(
                f"required {family} entry {name!r} is absent from the "
                f"{where}producer output -- absence of evidence is "
                f"FAILURE, never PASS")
            continue
        if not isinstance(entry, dict):
            continue
        status = entry.get("status")
        if isinstance(status, str) and _is_missing(status):
            findings.append(
                f"{name}: status is {status!r} in the {where}producer "
                f"output, which never satisfies a required {family} entry")
        for field in entry_fields:
            if not _is_missing(entry.get(field)):
                continue
            hint = ""
            if (field == PRODUCER_LANDMARK_FIELD
                    and not _is_missing(
                        entry.get(CONTRACT_LANDMARK_FIELD))):
                hint = (
                    f" (it supplies {CONTRACT_LANDMARK_FIELD!r}, which is "
                    f"the CONTRACT's declared definition of the quantity, "
                    f"not what this producer actually used)")
            findings.append(
                f"{name}: required field {field!r} is missing or "
                f"unmeasured in the {where}producer output{hint}")

    return findings


def check_producer_blocks(manifest, contract: dict,
                          side: str | None = None) -> list:
    """Assert the top-level blocks a contract requires a manifest to carry.

    Declared as `_producer_requirements.required_blocks` at the contract's
    top level. This catches the whole-block absence that made the
    reproduction pass: an import manifest of `{schema, humanoid}` is
    missing `skeleton`, `hands` and `measurements` entirely, and every
    per-family check reads a block that is not there.
    """
    reqs = producer_requirements(contract, None)
    if not reqs or not _applies_to_side(reqs, side):
        return []
    findings = []
    manifest = manifest if isinstance(manifest, dict) else {}
    where = f"{side} " if side else ""
    for block in _requirement_list(reqs, "required_blocks"):
        if _is_missing(manifest.get(block)):
            findings.append(
                f"required block {block!r} is absent from the {where}"
                f"manifest -- absence of evidence is FAILURE, never PASS")
    return findings


def check_hand_digit_structure(hand: dict, side: str,
                               contract: dict) -> list:
    """Assert four-digit contract on one hand manifest block.

    Returns a list of structural findings. Any non-empty list is a
    FAIL — tolerances do not apply to digit count.
    """
    findings = []
    expected = (contract.get("hands") or {}).get("digit_count", 4)
    declared = hand.get("digits_declared")
    geometry = hand.get("digit_geometry_count")
    if declared is not None and declared != expected:
        findings.append(
            f"{side}: digits_declared is {declared}, contract requires "
            f"{expected}")
    if geometry is not None and geometry != expected:
        findings.append(
            f"{side}: digit_geometry_count is {geometry}, contract "
            f"requires {expected}")

    ring_bones = hand.get("ring_bones") or []
    if ring_bones:
        findings.append(
            f"{side}: ring bones present: {sorted(ring_bones)}")

    ring_groups = hand.get("ring_vertex_groups") or []
    if ring_groups:
        findings.append(
            f"{side}: ring vertex groups present: {sorted(ring_groups)}")

    ring_vertices = hand.get("ring_vertices") or 0
    if ring_vertices:
        findings.append(
            f"{side}: {ring_vertices} ring-finger vertices remain in "
            f"the mesh")

    orphans = hand.get("orphan_weight_groups") or []
    ring_orphans = [g for g in orphans
                    if any(tok in g for tok in _forbidden_ring_tokens(contract))]
    if ring_orphans:
        findings.append(
            f"{side}: orphan ring weight groups: {sorted(ring_orphans)}")

    regions = hand.get("geometry_regions") or []
    forbidden_regions = ((contract.get("hands") or {})
                         .get("forbidden") or {}).get("geometry_regions") or []
    bad_regions = [r for r in regions if r in forbidden_regions]
    if bad_regions:
        findings.append(
            f"{side}: forbidden geometry regions: {sorted(bad_regions)}")

    return findings


def check_export_hands(manifest: dict, contract: dict,
                       side: str | None = "export") -> list:
    """Validate Blender export manifest hand assertions.

    Presence first: `check_hand_digit_structure` reports nothing about a
    hand block that is not there, because every one of its checks is
    guarded on the field being supplied.
    """
    findings = []
    hands = (manifest or {}).get("hands")
    findings.extend(
        check_required_presence(hands, contract, "hands", side))
    hands = hands or {}
    for hand_side in ("Left", "Right"):
        hand = hands.get(hand_side) or {}
        findings.extend(check_hand_digit_structure(hand, hand_side, contract))
    return findings


def check_import_hands(manifest: dict, contract: dict,
                       side: str | None = "import") -> list:
    """Validate Unity import manifest hand assertions."""
    return check_export_hands(manifest, contract, side)


def check_measurement_semantics(measurements: dict,
                                contract: dict,
                                side: str | None = None) -> list:
    """Refuse measurements that alias incompatible landmarks.

    LANDMARK vs LANDMARK_USED — the split, settled.

    `landmark` is the CONTRACT's declared definition of a quantity.
    `landmark_used` is what the PRODUCER actually used. The contract's
    own records carry both, meaning those two different things, and the
    contract requires a producer to supply `landmark_used`.

    They are not merged, and the resolution is deliberately asymmetric:

    * REQUIRING is strict. `check_required_presence` demands literally
      `landmark_used`, because a producer echoing the contract's
      `landmark` has restated what it was SUPPOSED to measure, not what
      it DID. Accepting the substitute there would weaken the rule.
    * DETECTING is permissive. The alias comparison below reads BOTH
      fields against the contract's declared landmark. Widening where
      the checker LOOKS can only ever catch more, never less.

    Be permissive about where you look for a violation; be strict about
    what you require. Reading only `landmark`, as this function used to,
    meant a producer that correctly reported an acromion surface tape in
    `landmark_used` — the contract-compliant field — sailed through:

        {"value_mm": 580.0,
         "landmark_used": "acromion_lateral_point_to_acromion_lateral_point"}
        -> []      # before; the substitution the contract exists to stop

    A producer that supplies both and disagrees with itself is also a
    finding. Previously undetectable, and it is the cheapest possible
    way to smuggle the substitution past a checker reading one field.
    """
    findings = []
    defs = contract.get("measurements") or {}
    findings.extend(
        check_required_presence(measurements, contract, "measurements",
                                side))
    for name, value in (measurements or {}).items():
        if name.startswith("_"):
            # Contract-internal blocks (`_producer_requirements`) are
            # declarations about measurements, never measurements.
            continue
        spec = defs.get(name)
        if spec is None:
            findings.append(
                f"measurement {name!r} is not declared in the contract")
            continue
        expected = spec.get("landmark")
        declared = used = None
        if isinstance(value, dict):
            declared = value.get(CONTRACT_LANDMARK_FIELD)
            used = value.get(PRODUCER_LANDMARK_FIELD)
        for field, actual in ((CONTRACT_LANDMARK_FIELD, declared),
                              (PRODUCER_LANDMARK_FIELD, used)):
            if (actual and expected and not _is_missing(actual)
                    and actual != expected):
                findings.append(
                    f"{name}: {field} is {actual!r}, contract requires "
                    f"{expected!r}")
        if (declared and used and not _is_missing(declared)
                and not _is_missing(used) and declared != used):
            findings.append(
                f"{name}: {PRODUCER_LANDMARK_FIELD} {used!r} contradicts "
                f"the producer's own {CONTRACT_LANDMARK_FIELD} "
                f"{declared!r}")
        if isinstance(value, dict):
            for forbidden in spec.get("must_not_alias") or []:
                if value.get("aliases") and forbidden in value["aliases"]:
                    findings.append(
                        f"{name}: aliases forbidden name {forbidden!r}")
            fed_as = value.get("fed_as")
            if fed_as and fed_as != name:
                target = defs.get(fed_as) or {}
                if fed_as in (spec.get("must_not_alias") or []):
                    findings.append(
                        f"{name}: value fed as {fed_as!r}, which is an "
                        f"explicitly forbidden alias")
                elif target.get("landmark") != expected:
                    findings.append(
                        f"{name}: fed as {fed_as!r} which measures "
                        f"{target.get('landmark')!r}, not "
                        f"{expected!r}")
    return findings


def _near(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def compare_numeric_measurements(export: dict, import_: dict,
                                 contract: dict) -> list:
    """Compare declared measurements between export and import."""
    findings = []
    tol_mm = ((contract.get("tolerances") or {})
              .get("position_mm", 0.5))
    export_m = (export or {}).get("measurements") or {}
    import_m = (import_ or {}).get("measurements") or {}
    for name, export_val in export_m.items():
        if name.startswith("_"):
            continue
        import_val = import_m.get(name)
        if import_val is None:
            findings.append(
                f"measurement {name!r} present in export, absent in "
                f"import")
            continue
        ev = export_val.get("value_mm") if isinstance(export_val, dict) else export_val
        iv = import_val.get("value_mm") if isinstance(import_val, dict) else import_val
        if ev is None or iv is None:
            continue
        try:
            ev = float(ev)
            iv = float(iv)
        except (TypeError, ValueError):
            # A non-numeric value_mm is an UNMEASURED sentinel, not a
            # number. Presence enforcement reports it; comparing it
            # would raise and take the whole report down.
            continue
        if not _near(ev, iv, tol_mm):
            findings.append(
                f"measurement {name!r}: export {ev} mm vs import "
                f"{iv} mm exceeds {tol_mm} mm tolerance")
    return findings


def compare_skeleton(export: dict, import_: dict,
                     contract: dict) -> list:
    """Compare hierarchy and bone inventory.

    Presence first, for the same reason as the hands: two absent bone
    lists produce two empty sets, and an empty set difference is not a
    match, it is a comparison that never happened.
    """
    findings = []
    export_sk = (export or {}).get("skeleton") or {}
    import_sk = (import_ or {}).get("skeleton") or {}
    findings.extend(
        check_required_presence(export_sk, contract, "skeleton", "export"))
    findings.extend(
        check_required_presence(import_sk, contract, "skeleton", "import"))
    export_bones = set(export_sk.get("bones") or [])
    import_bones = set(import_sk.get("bones") or [])
    missing = sorted(export_bones - import_bones)
    extra = sorted(import_bones - export_bones)
    if missing:
        findings.append(f"bones missing after import: {missing}")
    if extra:
        findings.append(f"unexpected bones after import: {extra}")
    expected = (contract.get("skeleton") or {}).get("core_bone_count")
    if expected and import_sk.get("bone_count") not in (None, expected):
        findings.append(
            f"import bone_count {import_sk.get('bone_count')} != contract "
            f"{expected}")
    return findings


def compare_humanoid(import_manifest: dict, contract: dict) -> list:
    """Verify Unity Humanoid mapping declarations."""
    findings = []
    humanoid = (import_manifest or {}).get("humanoid") or {}
    if humanoid.get("animation_type") != "Humanoid":
        findings.append(
            f"animation_type is {humanoid.get('animation_type')!r}, "
            f"required Humanoid")
    required = ((contract.get("unity_humanoid") or {})
                .get("required_mappings") or [])
    mapped = set((humanoid.get("mapped_bones") or {}).keys())
    missing = [b for b in required if b not in mapped]
    if missing:
        findings.append(f"humanoid mappings missing: {missing}")
    for slot in ((contract.get("unity_humanoid") or {})
                 .get("intentionally_unmapped") or []):
        if slot in mapped:
            findings.append(
                f"humanoid slot {slot!r} is mapped but contract "
                f"requires it empty")
    return findings


def compare_semantics(export_manifest: dict, import_manifest: dict,
                      contract: dict) -> dict:
    """Full semantic comparison between export and import manifests.

    Returns a report with every finding category evaluated. Structural
    differences are never tolerance-banded.
    """
    export_findings = []
    import_findings = []
    cross_findings = []

    if export_manifest.get("schema") != EXPORT_SCHEMA:
        export_findings.append(
            f"export schema must be {EXPORT_SCHEMA!r}")
    if import_manifest.get("schema") != IMPORT_SCHEMA:
        import_findings.append(
            f"import schema must be {IMPORT_SCHEMA!r}")

    export_findings.extend(
        check_producer_blocks(export_manifest, contract, "export"))
    import_findings.extend(
        check_producer_blocks(import_manifest, contract, "import"))
    export_findings.extend(
        check_export_hands(export_manifest, contract))
    import_findings.extend(
        check_import_hands(import_manifest, contract))
    export_findings.extend(
        check_measurement_semantics(
            export_manifest.get("measurements"), contract, "export"))
    import_findings.extend(
        check_measurement_semantics(
            import_manifest.get("measurements"), contract, "import"))
    cross_findings.extend(
        compare_numeric_measurements(export_manifest, import_manifest,
                                     contract))
    cross_findings.extend(
        compare_skeleton(export_manifest, import_manifest, contract))
    cross_findings.extend(
        compare_humanoid(import_manifest, contract))

    all_findings = export_findings + import_findings + cross_findings
    return {
        "schema": "af-semantic-comparison/1",
        "avatar_id": contract.get("avatar_id"),
        "export_findings": export_findings,
        "import_findings": import_findings,
        "cross_findings": cross_findings,
        "findings": all_findings,
        "pass": not all_findings,
        "verdict": (CURRENT if not all_findings
                    else BLENDER_UNITY_PARITY_FAIL),
    }


def evaluate_unity_semantics(export_manifest: dict | None,
                             import_manifest: dict | None,
                             contract: dict) -> dict:
    """One semantic link in parity vocabulary.

    Returns a parity._link row suitable for joining the provenance
    chain once parity.py is extended by the Lead.
    """
    if export_manifest is None:
        return _link(SEMANTIC_LINK, ABSENT,
                     "no Blender export manifest was supplied")
    if import_manifest is None:
        return _link(SEMANTIC_LINK, ABSENT,
                     "no Unity import manifest was supplied")

    report = compare_semantics(export_manifest, import_manifest,
                               contract)
    facts = {
        "finding_count": len(report["findings"]),
        "findings": report["findings"][:20],
        "verdict": report["verdict"],
    }
    if report["pass"]:
        return _link(SEMANTIC_LINK, CURRENT,
                     "Unity import semantics match the Blender export",
                     **facts)
    return _link(
        SEMANTIC_LINK, BROKEN,
        f"{BLENDER_UNITY_PARITY_FAIL}: {len(report['findings'])} "
        f"semantic difference(s) — "
        + "; ".join(report["findings"][:3]),
        **facts)


def declares_forbidden_digit_geometry(export_manifest: dict) -> bool:
    """Does THIS MANIFEST declare geometry the contract forbids?

    Read off the manifest in hand, never off a generation id. A
    generation string names a build; it says nothing about what that
    build's mesh contains, and binding an expectation to one is how a
    retracted finding survives as executable code.
    """
    for side in (export_manifest.get("hands") or {}).values():
        if not isinstance(side, dict):
            continue
        if side.get("ring_vertices"):
            return True
        if side.get("ring_vertex_groups") or side.get("ring_bones"):
            return True
        if side.get("orphan_weight_groups"):
            return True
        declared = side.get("digits_declared")
        geometry = side.get("digit_geometry_count")
        if declared is not None and geometry is not None \
                and geometry != declared:
            return True
    return False


def run_canary(generation: str, export_manifest: dict,
               import_manifest: dict | None,
               contract: dict, expect_fail: bool | None = None) -> dict:
    """Canary the semantic layer against a manifest of known state.

    WHY THIS NO LONGER KEYS OFF A GENERATION ID. It used to hardcode
    `generation.startswith("7fb2dbdbed07")` and assert that build MUST
    fail the four-digit assertion, on the stated grounds that its mesh
    "still carries 150 ring-finger vertices per hand weighted to
    deleted bones". That finding was retracted: it came from
    `blender_scripts/builder/v2/data/production_base`, the procedural
    lb1-r9 five-digit body, which is a DIFFERENT CHARACTER. Direct
    measurement of `5.0.0-pc-chainrepair/c15_solved.blend` -- the
    promoted master 7fb2dbdbed07 itself, not the candidate -- records
    `armature_has_ring_bones: []` and `ring_geometry: {}` across 59
    bones carrying Thumb, Index, Middle and Little only
    (`docs/r14/evidence/z-blender-1/p0_inventory.json`).

    So the old canary demanded a FAILURE from a compliant build, and
    `canary_ok` was true only when the comparison failed. Run against
    the real master it would have reported the PARITY LAYER as broken
    when the layer was right and the canary was wrong.

    The negative control is kept, because a gate that cannot fail
    proves nothing. What changes is where the expectation comes from:
    the manifest's own declared geometry, or an explicit `expect_fail`
    from a caller that knows. Never an identifier.

    NOTE ON SCOPE. `expected_fail` answers one question only — does this
    manifest declare forbidden DIGIT GEOMETRY. It is not a prediction
    that the whole comparison passes. A manifest can declare no
    forbidden geometry and still fail the comparison for an unrelated
    reason, an omitted required measurement being the obvious one, and
    that is the presence rule working rather than the canary breaking.
    """
    comparison = compare_semantics(
        export_manifest, import_manifest or {}, contract)
    link = evaluate_unity_semantics(export_manifest,
                                    import_manifest or {},
                                    contract)
    if expect_fail is None:
        expected_fail = declares_forbidden_digit_geometry(export_manifest)
        basis = "the export manifest's own declared digit geometry"
    else:
        expected_fail = bool(expect_fail)
        basis = "an explicit expect_fail from the caller"
    canary_ok = (not comparison["pass"]) if expected_fail else comparison["pass"]
    return {
        "schema": "af-semantic-canary/2",
        "generation": generation,
        "expected_fail": expected_fail,
        "expectation_basis": basis,
        "canary_ok": canary_ok,
        "comparison": comparison,
        "link": link,
        "why": (
            "this manifest declares digit geometry the contract forbids, "
            "so semantic parity MUST fail; a layer that passes it is "
            "worthless"
            if expected_fail else
            "this manifest declares no forbidden digit geometry, so "
            "semantic parity is expected to pass"),
    }


def contract_digest(contract: dict) -> str:
    return digest(contract)
