"""Which character is this? — the question nothing here could answer.

Every existing consumer picks its subject by POSITION, by SIZE, or by
iterating everything:

    lb_correct/common.py:193   armature_of()  -> the FIRST armature
    motion/shoulder_width_probe.py:77 _shell() -> the BIGGEST mesh
    motion/region_freeze.py:61 _read()        -> EVERY mesh
    motion/gates.py:1099 evaluate(facts)      -> no avatar_id at all
    lb_correct/c16_arm_silhouette.py:117      -> globs EVERY character's
                                                 anatomy contract

None of those is wrong about geometry. All of them are silent about
subject, and that silence has already cost a day: `KeyError: 'Ring1.R'`
was read as proof that Zyvrax had a fifth finger and nearly deleted 150
vertices per hand. It came from `builder/v2/data/production_base/
weights.json`, a rig that shares SIX of its names with Zyvrax's 59.

    A red test names a defect. It does not name a subject.

WHAT IDENTITY IS NOT
--------------------
It is not a bone count. Zyvrax has 59 bones; the limb rebuild may
legitimately add twist and corrective bones, and a count-keyed check
would refuse the very rig this campaign is trying to build. That is the
failure mode this module is designed to avoid, and `assert_avatar`
never compares a total.

It is not rest geometry either, and that is measured rather than
assumed: `5.0.0-pc-chainrepair` and `6.0.0-pc-armredesign` are both
unambiguously Lord Zyvrax, share an identical parent map, and agree on
ZERO of their 118 bone head/tail triples -- the largest disagreement is
113.024 mm. Coordinates are a version pin, never an identity test.

WHAT IDENTITY IS
----------------
Required core bone NAMES, their ANCESTRY (not their direct parent --
inserting a twist bone re-parents its child and must stay legal), the
four-digit hand structure, and the absence of any Ring.

NO bpy. This module takes plain data structures so it is unit-testable
without Blender, and so the Blender-side callers can adopt it without
inverting their dependency.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from factory.motion.contracts import (ContractError, canonical_json, digest,
                                      validate_against)

SCHEMA_V1 = "af-identity-contract/1"
SCHEMA_V2 = "af-identity-contract/2"
SCHEMA_V3 = "af-identity-contract/3"
#: The historical name. Every pre-existing consumer reads it and means
#: version 1; it is left pointing there on purpose.
SCHEMA = SCHEMA_V1
SCHEMA_V2_FILE = "af-identity-contract-2.schema.json"
SCHEMA_V3_FILE = "af-identity-contract-3.schema.json"

CONTRACT_DIR = Path("contracts") / "identity"

#: The current product. Version 2 contracts are selected by an explicit
#: binding (path + full sha256) carried in a candidate manifest; these
#: literals exist so `current_lord_z_binding` can name the committed
#: contract, and nowhere else.
LORD_Z_AVATAR_ID = "lord-z"
LORD_Z_LINEAGE_ID = "lord-z-full-rebuild-v1"
LORD_Z_CONTRACT_PATH = "contracts/identity/lord-z.json"

# --- finding codes ---------------------------------------------------
#
# Every one of these is a REFUSAL. Observations that are not refusals
# are reported under `observations` instead, so a caller never has to
# read severity out of prose.

ALIAS_UNRESOLVED = "ALIAS_UNRESOLVED"
NO_ARMATURE = "NO_ARMATURE"
AMBIGUOUS_ARMATURE = "AMBIGUOUS_ARMATURE"
FORBIDDEN_BONE = "FORBIDDEN_BONE"
FORBIDDEN_VERTEX_GROUP = "FORBIDDEN_VERTEX_GROUP"
MISSING_CORE_BONE = "MISSING_CORE_BONE"
BROKEN_CORE_ANCESTRY = "BROKEN_CORE_ANCESTRY"
DIGIT_STRUCTURE_WRONG = "DIGIT_STRUCTURE_WRONG"

#: Reported, never refused. An extra bone nobody designed is worth a
#: human's attention; it is not grounds to block a build.
UNRECOGNISED_BONE = "UNRECOGNISED_BONE"


class IdentityError(ContractError):
    """An identity contract that cannot be trusted."""


# --- contract loading ------------------------------------------------

def contract_path(repo_root, avatar_id: str) -> Path:
    return Path(repo_root) / CONTRACT_DIR / f"{avatar_id}.json"


def load_contract(avatar_id, repo_root, path=None) -> dict:
    """Read one identity contract, refusing an incoherent one.

    Dispatches on the document's own `schema`: versions 1 and 2 keep
    their historical interpretations; version 3 declares a first product
    without predecessor records. An unknown version refuses.
    """
    repo_root = Path(repo_root)
    path = Path(path) if path else contract_path(repo_root, avatar_id)
    if not path.is_file():
        raise IdentityError(f"no identity contract at {path}", path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise IdentityError(f"cannot read {path}: {exc}", path) from exc
    except ValueError as exc:
        raise IdentityError(f"{path} is not JSON: {exc}", path) from exc
    schema = data.get("schema") if isinstance(data, dict) else None
    validator = VALIDATORS.get(schema)
    if validator is None:
        raise IdentityError(
            f"{path}: unknown identity contract schema {schema!r}; "
            f"known: {sorted(VALIDATORS)}", path)
    problems = validator(data, repo_root)
    if problems:
        raise IdentityError(
            f"{path} is not a coherent identity contract: "
            + "; ".join(problems[:4]), path, problems)
    return data


def find_contract(repo_root, avatar_id: str) -> dict:
    """The identity contract governing `avatar_id`, by alias.

    The contract file is named for the CANONICAL slug, so a caller
    holding a historical alias -- and `lord-beeruz` is still the live
    name of every path under `builds/_work`, `assets/reference` and the
    campaign ledger -- would otherwise have to know the new name to ask
    the question. Tries the direct filename, then asks EVERY contract in
    the directory whether it claims the alias.

    AMBIGUITY REFUSES. `lord-beeruz` is an alias of the historical
    four-digit contract AND of the current five-digit one, and a
    first-match here would let a free alias select whichever file sorts
    first -- which is how old evidence gets silently reinterpreted.
    Candidate adoption never comes through here; it uses
    `load_bound_contract`, which takes a path and a full sha256.
    """
    repo_root = Path(repo_root)
    direct = contract_path(repo_root, avatar_id)
    if direct.is_file():
        direct_contract = load_contract(avatar_id, repo_root)
        # Historical ids retain their original filename precedence. A first
        # product has no historical ambiguity exemption: inspect all claims.
        if direct_contract.get("schema") != SCHEMA_V3:
            return direct_contract
    claimants = []
    for path in sorted((repo_root / CONTRACT_DIR).glob("*.json")):
        candidate = load_contract(None, repo_root, path=path)
        if resolve_alias(candidate, avatar_id):
            claimants.append((path, candidate))
    if len(claimants) > 1:
        raise IdentityError(
            f"{avatar_id!r} is ambiguous: "
            f"{[p.name for p, _ in claimants]} all claim it as an alias. "
            f"A free alias cannot select a contract; bind one by path and "
            f"full sha256 (load_bound_contract) or ask by its exact id.")
    if claimants:
        return claimants[0][1]
    raise IdentityError(
        f"no identity contract in {repo_root / CONTRACT_DIR} claims "
        f"{avatar_id!r}")


# --- the binding ------------------------------------------------------
#
# A candidate names its contract. Not by alias, not by whichever file
# sorts first, and not by the checkout it happens to be read in: by a
# relative path under contracts/identity and the full sha256 of the
# bytes at that path when the candidate was made.

@dataclass(frozen=True, slots=True)
class IdentityBinding:
    avatar_id: str
    lineage_id: str
    contract_path: str
    contract_sha256: str


_BINDING_KEYS = ("avatar_id", "lineage_id", "contract_path",
                 "contract_sha256")


def _sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding_from_manifest(manifest) -> IdentityBinding:
    """The explicit binding a manifest carries, or a refusal."""
    block = (manifest or {}).get("identity") if isinstance(manifest, dict) \
        else None
    if not isinstance(block, dict):
        raise IdentityError(
            "the manifest carries no `identity` block; a candidate must "
            "bind its contract explicitly and a free alias is not a binding")
    missing = [k for k in _BINDING_KEYS
               if not isinstance(block.get(k), str) or not block[k]]
    if missing:
        raise IdentityError(
            f"the manifest's identity block lacks {missing}")
    return IdentityBinding(*(block[k] for k in _BINDING_KEYS))


def _checked_contract_path(text: str) -> PurePosixPath:
    rel = PurePosixPath(text)
    parts = rel.parts
    if (rel.is_absolute() or "\\" in text or ".." in parts or "." in parts
            or len(parts) != 3 or parts[:2] != ("contracts", "identity")
            or not parts[2].endswith(".json")):
        raise IdentityError(
            f"contract_path must be contracts/identity/<id>.json, not "
            f"{text!r}")
    return rel


def load_bound_contract(manifest, repo_root) -> dict:
    """The contract a candidate BOUND, verified byte-for-byte.

    Refuses a missing binding, a path outside contracts/identity, a
    contract whose bytes no longer hash to the bound digest, an
    avatar_id the contract does not carry, and a lineage the contract
    does not name. Direct historical ids keep their version-1 files;
    this route simply never reaches for an alias.
    """
    binding = manifest if isinstance(manifest, IdentityBinding) \
        else binding_from_manifest(manifest)
    repo_root = Path(repo_root)
    rel = _checked_contract_path(binding.contract_path)
    path = repo_root.joinpath(*rel.parts)
    if not path.is_file():
        raise IdentityError(f"bound contract is absent: {path}", path)
    actual = _sha256_of(path)
    if actual != binding.contract_sha256:
        raise IdentityError(
            f"{path} hashes {actual}; the candidate bound contract_sha256 "
            f"{binding.contract_sha256}. The contract changed after the "
            f"candidate was made, or the binding is stale.", path)
    contract = load_contract(None, repo_root, path=path)
    if contract.get("avatar_id") != binding.avatar_id:
        raise IdentityError(
            f"{path} is avatar_id {contract.get('avatar_id')!r}; the "
            f"candidate bound avatar_id {binding.avatar_id!r}", path)
    if contract.get("schema") == SCHEMA_V2 or "lineage_id" in contract:
        if contract.get("lineage_id") != binding.lineage_id:
            raise IdentityError(
                f"{path} is lineage_id {contract.get('lineage_id')!r}; "
                f"the candidate bound lineage_id {binding.lineage_id!r}",
                path)
    return contract


def current_lord_z_binding(repo_root) -> IdentityBinding:
    """The binding a NEW Lord Z candidate writes: the committed v2
    contract by path and the full sha256 of its bytes right now."""
    repo_root = Path(repo_root)
    path = repo_root.joinpath(*PurePosixPath(LORD_Z_CONTRACT_PATH).parts)
    if not path.is_file():
        raise IdentityError(f"no Lord Z identity contract at {path}", path)
    return IdentityBinding(LORD_Z_AVATAR_ID, LORD_Z_LINEAGE_ID,
                           LORD_Z_CONTRACT_PATH, _sha256_of(path))


def _check_contract_v1(contract: dict, repo_root=None) -> list:
    """Version 1, EXACTLY as before: the historical four-digit shape."""
    problems = []
    if contract.get("schema") != SCHEMA_V1:
        problems.append(
            f"schema must be {SCHEMA_V1!r}, not {contract.get('schema')!r}")
    for key in ("avatar_id", "aliases", "core_bones", "forbidden",
                "digits", "optional_deformation_bones"):
        if key not in contract:
            problems.append(f"missing required key {key!r}")
    core = contract.get("core_bones") or {}
    if not core.get("required"):
        problems.append("core_bones.required is empty")
    digits = contract.get("digits") or {}
    if digits.get("count_per_hand") != 4:
        problems.append(
            f"digits.count_per_hand must be 4 for this character, not "
            f"{digits.get('count_per_hand')!r}")
    return problems


#: Kept under its old name for any caller that imported it.
_check_contract_shape = _check_contract_v1


def _check_contract_v2(contract: dict, repo_root=None) -> list:
    """Version 2: the JSON schema first, then AGREEMENT.

    No character-specific count lives here. The count must equal the
    number of enumerated digit names; every {side}{digit}{joint} bone
    must be required; each digit's Proximal must descend from its side's
    Hand on BOTH sides; and no forbidden pattern may match a required
    bone, so a leftover four-digit Ring prohibition cannot coexist with
    a required Ring chain.
    """
    problems = []
    if repo_root is not None:
        try:
            validate_against(contract, SCHEMA_V2_FILE, repo_root,
                             path="identity contract")
        except ContractError as exc:
            problems.extend(exc.problems or [str(exc)])
    if contract.get("avatar_id") != LORD_Z_AVATAR_ID:
        problems.append(
            f"a version-2 contract is the current product: avatar_id must "
            f"be {LORD_Z_AVATAR_ID!r}, not {contract.get('avatar_id')!r}")
    if not isinstance(contract.get("lineage_id"), str) \
            or not contract.get("lineage_id"):
        problems.append("lineage_id must name the current lineage explicitly")
    problems.extend(_check_five_digit_agreement(contract))
    problems.extend(_check_product_resolution(contract))
    return problems


def _check_five_digit_agreement(contract: dict) -> list:
    """Shared anatomy checks; historical v1 never enters this path."""
    problems = []
    digits = contract.get("digits") or {}
    names = list(digits.get("names") or [])
    joints = list(digits.get("joints") or [])
    sides = list(digits.get("sides") or [])
    count = digits.get("count_per_hand")
    if count != len(names):
        problems.append(
            f"digits.count_per_hand is {count!r} but {len(names)} digit "
            f"names are enumerated: {names}")
    required_digits = ["Thumb", "Index", "Middle", "Ring", "Little"]
    if names != required_digits:
        problems.append(
            f"digits.names must enumerate {required_digits} in order, "
            f"not {names}")
    if joints != ["Proximal", "Intermediate", "Distal"]:
        problems.append(f"digits.joints must be the three Humanoid "
                        f"phalanges, not {joints}")
    if sorted(sides) != ["Left", "Right"]:
        problems.append(f"digits.sides must be both sides, not {sides}")
    core = contract.get("core_bones") or {}
    required = set(core.get("required") or [])
    required |= set((core.get("character_bones") or {}).get("required") or [])
    ancestry = (core.get("ancestry") or {}).get("descendant_of") or {}
    for side in sides:
        for digit in names:
            for joint in joints:
                bone = f"{side}{digit}{joint}"
                if bone not in required:
                    problems.append(
                        f"digit bone {bone!r} is not a required core bone")
            proximal = f"{side}{digit}{joints[0]}" if joints else None
            if proximal and ancestry.get(proximal) != f"{side}Hand":
                problems.append(
                    f"{proximal!r} must descend from {side}Hand; ancestry "
                    f"says {ancestry.get(proximal)!r}")
    forbidden = contract.get("forbidden") or {}
    for key in ("bone_patterns", "vertex_group_patterns"):
        for pattern in forbidden.get(key) or []:
            try:
                rx = re.compile(pattern)
            except re.error as exc:
                problems.append(f"forbidden.{key} {pattern!r}: {exc}")
                continue
            hit = sorted(b for b in required if rx.search(b))
            if hit:
                problems.append(
                    f"forbidden.{key} {pattern!r} matches required bones "
                    f"{hit[:4]}: a forbidden pattern may not contradict a "
                    f"required chain (Ring is required here)")
    return problems


def _check_contract_v3(contract: dict, repo_root=None) -> list:
    """A first-product declaration carries no fabricated predecessor."""
    problems = []
    if repo_root is not None:
        try:
            validate_against(contract, SCHEMA_V3_FILE, repo_root,
                             path="identity contract")
        except ContractError as exc:
            # Do not traverse structurally invalid data as though it were valid.
            return list(exc.problems or [str(exc)])
    problems.extend(_check_five_digit_agreement(contract))
    problems.extend(_check_product_resolution(contract))
    if contract.get("origin") != "FIRST_PRODUCT" or "supersedes" in contract:
        problems.append("a first product has no predecessor or supersedes record")
    if "predecessor_manifest" in (contract.get("publish") or {}):
        problems.append("a first product has no predecessor_manifest")
    aliases = contract.get("aliases") or {}
    if aliases.get("canonical_slug") != contract.get("avatar_id"):
        problems.append("aliases.canonical_slug must equal avatar_id")
    # Lesson retrieval interprets additional slugs as predecessor chronicles.
    # A first product may use display names/bare stems, but has no such logs.
    if aliases.get("slugs") != [contract.get("avatar_id")]:
        problems.append("a first product's aliases.slugs contains only avatar_id")
    known = {_normalise(contract.get("avatar_id"))}
    for key in ("slugs", "bare_stems", "display_names"):
        known.update(_normalise(n) for n in aliases.get(key) or [])
    blocked = {_normalise(n) for n in
               (aliases.get("not_an_avatar_id") or {}).get("tokens") or []}
    if known & blocked:
        problems.append("an alias may not also be a not_an_avatar_id token")
    if _normalise(contract.get("lineage_id")) in known:
        problems.append("a lineage id is not an avatar alias")

    core = contract.get("core_bones") or {}
    required = set(core.get("required") or [])
    required.update((core.get("character_bones") or {}).get("required") or [])
    ancestry = (core.get("ancestry") or {}).get("descendant_of") or {}
    for child, ancestor in ancestry.items():
        if child not in required or ancestor not in required:
            problems.append(f"ancestry {child!r} -> {ancestor!r} must name required bones")
        seen = {child}
        cursor = ancestor
        while cursor:
            if cursor in seen:
                problems.append(f"core ancestry contains a cycle at {child!r}")
                break
            seen.add(cursor)
            cursor = ancestry.get(cursor)
    for side in ("Left", "Right"):
        for digit in ("Thumb", "Index", "Middle", "Ring", "Little"):
            for joint, parent in (("Intermediate", "Proximal"),
                                  ("Distal", "Intermediate")):
                bone, ancestor = f"{side}{digit}{joint}", f"{side}{digit}{parent}"
                if ancestry.get(bone) != ancestor:
                    problems.append(f"{bone!r} must descend from {ancestor!r}")
    for pattern in (contract.get("optional_deformation_bones") or {}).get("patterns") or []:
        try:
            re.compile(pattern)
        except re.error as exc:
            problems.append(f"optional_deformation_bones.patterns {pattern!r}: {exc}")
    return problems


VALIDATORS = {SCHEMA_V1: _check_contract_v1, SCHEMA_V2: _check_contract_v2,
              SCHEMA_V3: _check_contract_v3}


# --- alias resolution ------------------------------------------------

def _normalise(token: str) -> str:
    """Case and separator are formatting; they are not identity."""
    return re.sub(r"[\s_]+", "-", str(token).strip().lower())


def resolve_alias(contract: dict, avatar_id: str):
    """Resolve `avatar_id` to the canonical slug, or None.

    CLOSED against the contract's enumerated alias list. A near-miss is
    not a match: `lord-beeruz-references` is a registry key and the
    generation campaign ids are durable spend-ledger keys. Neither may
    select a character. Fails closed by returning None.

    The full list of tokens that contain an alias without naming a
    character lives in the contract under `aliases.not_an_avatar_id` —
    here rather than in this docstring, because `factory/` outside
    `factory/generation/providers/` may not name a paid provider and a
    campaign id does. `tests/unit/generation/test_neutrality.py`
    enforces that, and caught this docstring.
    """
    aliases = contract.get("aliases") or {}
    canonical = aliases.get("canonical_slug") or contract.get("avatar_id")
    if avatar_id is None:
        return None
    want = _normalise(avatar_id)
    blocked = {
        _normalise(t)
        for t in (aliases.get("not_an_avatar_id") or {}).get("tokens") or []
    }
    if want in blocked:
        return None
    known = set()
    for key in ("slugs", "bare_stems", "display_names"):
        known.update(_normalise(t) for t in aliases.get(key) or [])
    known.add(_normalise(canonical))
    return canonical if want in known else None


# --- product resolution (LESSON RETRIEVAL ONLY) ------------------------
#
# A different question from `find_contract`. That one asks "which
# contract GOVERNS this id" and must refuse `lord-beeruz` as ambiguous.
# This one asks "which PRODUCT's lessons does a session asking by this
# name need", and every name of the one character -- its slugs, its
# display names, a release variant such as `lord-z-v1`, and a recorded
# misspelling such as `lord-zythrax` -- must land on the same product,
# because a name that resolves to an empty product of its own reads
# exactly like "nothing was learned".
#
# `product_resolution` is read HERE and nowhere else. resolve_alias and
# find_contract never see it, so a variant can never select a contract.

PRODUCT_RESOLUTION_KEY = "product_resolution"


def _variant_tokens(contract: dict) -> dict:
    """{normalised token: (matched_as, release_variant_entry|None)}."""
    block = contract.get(PRODUCT_RESOLUTION_KEY) or {}
    out = {}
    for token in (block.get("spelling_variants") or {}).get("tokens") or []:
        out[_normalise(token)] = ("spelling_variant", None)
    for entry in block.get("release_variants") or []:
        out[_normalise(entry.get("id", ""))] = ("release_variant", entry)
    return out


def _alias_kind(contract: dict, want: str):
    aliases = contract.get("aliases") or {}
    canonical = aliases.get("canonical_slug") or contract.get("avatar_id")
    if want == _normalise(canonical):
        return "canonical"
    for key, kind in (("slugs", "slug"), ("display_names", "display_name"),
                      ("bare_stems", "bare_stem")):
        if want in {_normalise(t) for t in aliases.get(key) or []}:
            return kind
    return None


def _blocked_everywhere(contracts, want: str) -> bool:
    for _, contract in contracts:
        tokens = ((contract.get("aliases") or {})
                  .get("not_an_avatar_id") or {}).get("tokens") or []
        if want in {_normalise(t) for t in tokens}:
            return True
    return False


def resolve_product(repo_root, token: str) -> dict:
    """The PRODUCT a name belongs to, for lesson retrieval. Never a
    governing contract, never a lineage selection.

    Returns product_id, requested_as, matched_as, lineage_id (only when
    the name pins one: the head's own slug or display name -> the head's
    lineage; a release variant -> the lineage it DECLARES, else None; a
    predecessor alias or a misspelling -> None), current_lineage_id,
    release_variant, contract_path/sha256 of the head, and
    historical_contract_path when a superseded contract also claims the
    name. A name no contract claims is its own product
    (matched_as `unclaimed`). A `not_an_avatar_id` token refuses.
    """
    repo_root = Path(repo_root)
    if token is None or not str(token).strip():
        raise IdentityError("an empty name resolves to no product")
    want = _normalise(token)
    contracts = []
    for path in sorted((repo_root / CONTRACT_DIR).glob("*.json")):
        contracts.append((path.relative_to(repo_root).as_posix(),
                          load_contract(None, repo_root, path=path)))
    if _blocked_everywhere(contracts, want):
        raise IdentityError(
            f"{token!r} is listed under an identity contract's "
            f"not_an_avatar_id tokens: it names a lineage, campaign or "
            f"registry key, never a character, and may not select a "
            f"product.")
    claims = []
    for path, contract in contracts:
        kind = _alias_kind(contract, want)
        entry = None
        if kind is None:
            kind, entry = _variant_tokens(contract).get(want, (None, None))
        if kind:
            claims.append((path, contract, kind, entry))
    if not claims:
        return {"product_id": str(token), "requested_as": token,
                "matched_as": "unclaimed", "lineage_id": None,
                "current_lineage_id": None, "release_variant": None,
                "contract_path": None, "contract_sha256": None,
                "historical_contract_path": None}
    superseded = {(c.get("supersedes") or {}).get("contract_path")
                  for _, c, _, _ in claims}
    heads = [c for c in claims if c[0] not in superseded]
    if len(heads) != 1:
        raise IdentityError(
            f"{token!r} resolves to {len(heads)} head contracts "
            f"({[c[0] for c in heads]}); a product needs exactly one, "
            f"reached through the contracts' own `supersedes`.")
    path, head, kind, entry = heads[0]
    canonical = ((head.get("aliases") or {}).get("canonical_slug")
                 or head["avatar_id"])
    historical = [c[0] for c in claims if c[0] in superseded]
    if kind in ("canonical", "display_name") and not historical:
        lineage = head.get("lineage_id")
    elif kind == "release_variant":
        lineage = (entry or {}).get("lineage_id")
    else:
        lineage = None
    return {"product_id": canonical, "requested_as": token,
            "matched_as": kind, "lineage_id": lineage,
            "current_lineage_id": head.get("lineage_id"),
            "release_variant": (entry or {}).get("id"),
            "contract_path": path,
            "contract_sha256": _sha256_of(repo_root / path),
            "historical_contract_path": historical[0] if historical else None}


def _check_product_resolution(contract: dict) -> list:
    """A retrieval variant may not shadow an alias or a blocked token."""
    problems = []
    if PRODUCT_RESOLUTION_KEY not in contract:
        return problems
    aliases = contract.get("aliases") or {}
    taken = set()
    for key in ("slugs", "display_names", "bare_stems"):
        taken |= {_normalise(t) for t in aliases.get(key) or []}
    taken.add(_normalise(aliases.get("canonical_slug")
                         or contract.get("avatar_id") or ""))
    blocked = {_normalise(t) for t in
               (aliases.get("not_an_avatar_id") or {}).get("tokens") or []}
    seen = set()
    block = contract[PRODUCT_RESOLUTION_KEY] or {}
    names = list((block.get("spelling_variants") or {}).get("tokens") or [])
    names += [e.get("id", "") for e in block.get("release_variants") or []]
    for name in names:
        want = _normalise(name)
        if want in blocked:
            problems.append(
                f"product_resolution names {name!r}, which is a "
                f"not_an_avatar_id token; a blocked token may not resolve")
        if want in taken:
            problems.append(
                f"product_resolution names {name!r}, which is already an "
                f"alias; a variant never duplicates one")
        if want in seen:
            problems.append(f"product_resolution names {name!r} twice")
        seen.add(want)
    if contract.get("lineage_id") and \
            _normalise(contract["lineage_id"]) in seen:
        problems.append("a lineage id is not a product variant")
    return problems


# --- object selection ------------------------------------------------
#
# An object is a plain mapping. Recognised keys:
#
#   name            str
#   type            "ARMATURE" | "MESH"
#   bones           {bone_name: {"parent": str|None, ...}}   (armature)
#   vertex_groups   [str]                                    (mesh)
#   vertices        int                                      (mesh)
#
# This is deliberately the shape the repo's own p0_inventory.json
# evidence already uses, so the assertion can be run against real
# captured rigs and not only against hand-written fixtures.

def _is(obj, kind: str) -> bool:
    return str(obj.get("type", "")).upper() == kind


def select_armature(objects, contract: dict):
    """The armature to inspect, and why it was chosen.

    Prefers a name the contract recognises. Falls back to a lone
    armature -- one armature is not ambiguous, whatever it is called --
    and refuses when several are present and none is recognised, rather
    than silently taking the first as `armature_of` does.
    """
    arms = [o for o in objects if _is(o, "ARMATURE")]
    known = {
        _normalise(n)
        for n in (contract.get("objects") or {}).get("armature_names") or []
    }
    named = [o for o in arms if _normalise(o.get("name")) in known]
    if len(named) == 1:
        return named[0], "matched a contract armature name"
    if not arms:
        return None, "no armature in these objects"
    if len(named) > 1:
        return None, (
            f"{len(named)} objects carry a contract armature name: "
            f"{sorted(o.get('name') for o in named)}")
    if len(arms) == 1:
        return arms[0], (
            "the only armature present; its name "
            f"{arms[0].get('name')!r} is not in the contract")
    return None, (
        f"{len(arms)} armatures present and none carries a contract "
        f"name: {sorted(o.get('name') for o in arms)}")


def _body_mesh(objects, contract: dict):
    """The body mesh by NAME, with the historical fallback made explicit.

    `shoulder_width_probe._shell` takes the biggest mesh by vertex count
    and documents that as a virtue. It is a reasonable fallback and a
    poor primary: it cannot tell Zyvrax's body from any other body. Here
    the name decides, and the size rule is what happens when no name is
    recognised -- recorded in `chosen_by` either way.
    """
    meshes = [o for o in objects if _is(o, "MESH")]
    if not meshes:
        return None, "no mesh in these objects"
    known = {
        _normalise(n)
        for n in (contract.get("objects") or {}).get("body_mesh_names") or []
    }
    named = [o for o in meshes if _normalise(o.get("name")) in known]
    if len(named) == 1:
        return named[0], "matched a contract body-mesh name"
    if len(named) > 1:
        return None, (
            f"{len(named)} objects carry a contract body-mesh name: "
            f"{sorted(o.get('name') for o in named)}")
    sized = [o for o in meshes if o.get("vertices") is not None]
    if not sized:
        return None, "no mesh name recognised and no vertex counts to fall back on"
    biggest = max(sized, key=lambda o: o.get("vertices") or 0)
    return biggest, (
        "FALLBACK: no contract body-mesh name matched; took the biggest "
        f"mesh by vertex count ({biggest.get('name')!r}, "
        f"{biggest.get('vertices')} verts)")


# --- the assertion ---------------------------------------------------

def _ancestors(bones: dict, name: str):
    """Walk to the root, tolerating a cycle rather than hanging on one."""
    seen = []
    cur = (bones.get(name) or {}).get("parent")
    while cur and cur not in seen:
        seen.append(cur)
        cur = (bones.get(cur) or {}).get("parent")
    return seen


def _finding(code, message, **extra):
    row = {"code": code, "message": message}
    row.update(extra)
    return row


def assert_avatar(objects, avatar_id, contract=None, repo_root=None):
    """Is this set of objects the named character?

    Returns a structured result. `ok` is True only when `findings` is
    empty. NEVER raises on a mismatch -- a refusal is data, so a caller
    can report every violation at once the way `factory validate` does.

    Names exactly which object and which armature it inspected, and how
    each was chosen, so a result can never be quietly about the wrong
    subject.
    """
    if contract is None:
        if repo_root is None:
            raise IdentityError(
                "assert_avatar needs a contract or a repo_root")
        contract = find_contract(repo_root, avatar_id)

    objects = [dict(o) for o in (objects or [])]
    findings = []
    observations = []

    canonical = resolve_alias(contract, avatar_id)
    if canonical is None:
        findings.append(_finding(
            ALIAS_UNRESOLVED,
            f"{avatar_id!r} does not resolve to any alias of "
            f"{contract.get('avatar_id')!r}",
            given=avatar_id))

    armature, arm_why = select_armature(objects, contract)
    body, body_why = _body_mesh(objects, contract)

    result = {
        "ok": False,
        "avatar_id": contract.get("avatar_id"),
        "requested_as": avatar_id,
        "resolved_to": canonical,
        "inspected": {
            "armature": (armature or {}).get("name"),
            "armature_chosen_by": arm_why,
            "body_mesh": (body or {}).get("name"),
            "body_mesh_chosen_by": body_why,
            "objects_seen": [o.get("name") for o in objects],
        },
        "bone_count": None,
        "findings": findings,
        "observations": observations,
        "digests": {},
    }

    if armature is None:
        findings.append(_finding(
            NO_ARMATURE if not any(_is(o, "ARMATURE") for o in objects)
            else AMBIGUOUS_ARMATURE,
            arm_why))
        return result

    bones = armature.get("bones") or {}
    names = list(bones)
    result["bone_count"] = len(names)

    core = contract.get("core_bones") or {}
    required = list(core.get("required") or [])
    required += list((core.get("character_bones") or {}).get("required") or [])
    forbidden = contract.get("forbidden") or {}

    # Forbidden first, and unconditionally. The production_base rig is
    # missing nearly every core bone AND carries Ring; if Ring were only
    # checked after a core-bone gate the refusal would name a count and
    # the real finding would never be printed.
    bone_pats = [re.compile(p) for p in forbidden.get("bone_patterns") or []]
    for name in sorted(names):
        for pat in bone_pats:
            if pat.search(name):
                findings.append(_finding(
                    FORBIDDEN_BONE,
                    f"bone {name!r} is forbidden: this character has four "
                    f"digits (Thumb, Index, Middle, Little) and no Ring",
                    bone=name, armature=armature.get("name")))
                break

    vg_pats = [
        re.compile(p) for p in forbidden.get("vertex_group_patterns") or []
    ]
    for obj in objects:
        if not _is(obj, "MESH"):
            continue
        for group in sorted(obj.get("vertex_groups") or []):
            for pat in vg_pats:
                if pat.search(group):
                    findings.append(_finding(
                        FORBIDDEN_VERTEX_GROUP,
                        f"mesh {obj.get('name')!r} carries vertex group "
                        f"{group!r}, which is forbidden: four digits, no Ring",
                        mesh=obj.get("name"), vertex_group=group))
                    break

    present = set(names)
    for name in required:
        if name not in present:
            findings.append(_finding(
                MISSING_CORE_BONE,
                f"required core bone {name!r} is absent from armature "
                f"{armature.get('name')!r}",
                bone=name, armature=armature.get("name")))

    ancestry = (core.get("ancestry") or {}).get("descendant_of") or {}
    for child, ancestor in sorted(ancestry.items()):
        if child not in present or ancestor not in present:
            continue  # already reported as MISSING_CORE_BONE
        if ancestor not in _ancestors(bones, child):
            findings.append(_finding(
                BROKEN_CORE_ANCESTRY,
                f"{child!r} is not a descendant of {ancestor!r}",
                bone=child, expected_ancestor=ancestor,
                actual_chain=_ancestors(bones, child)))

    findings.extend(_digit_findings(present, contract, armature))

    # Extra bones: matched patterns pass in silence, unmatched ones are
    # an observation. Neither refuses -- this is the field that lets the
    # limb rebuild add twist bones without changing character.
    opt = contract.get("optional_deformation_bones") or {}
    opt_pats = [re.compile(p) for p in opt.get("patterns") or []]
    forbidden_names = {f.get("bone") for f in findings
                       if f["code"] == FORBIDDEN_BONE}
    for name in sorted(present - set(required) - forbidden_names):
        if not any(p.match(name) for p in opt_pats):
            observations.append(_finding(
                UNRECOGNISED_BONE,
                f"bone {name!r} matches no required core bone and no "
                f"optional-deformation pattern; recorded, not refused",
                bone=name))

    result["digests"] = {
        "skeleton_topology_digest": skeleton_topology_digest(bones),
        "core_bone_set_digest": core_bone_set_digest(present, contract),
    }
    result["ok"] = not findings
    return result


def _digit_findings(present: set, contract: dict, armature: dict) -> list:
    """Four digits per hand, each with all three joints.

    Counts DIGITS, which is anatomy and owner-permanent. Never counts
    bones, which is a build artefact.
    """
    digits = contract.get("digits") or {}
    names = list(digits.get("names") or [])
    joints = list(digits.get("joints") or [])
    sides = list(digits.get("sides") or [])
    expected = digits.get("count_per_hand")
    findings = []
    for side in sides:
        complete = []
        for digit in names:
            wanted = [f"{side}{digit}{j}" for j in joints]
            if all(w in present for w in wanted):
                complete.append(digit)
        if len(complete) != expected:
            findings.append(_finding(
                DIGIT_STRUCTURE_WRONG,
                f"{side} hand has {len(complete)} complete digits "
                f"({complete or 'none'}), contract requires {expected} "
                f"({names})",
                side=side, complete_digits=complete,
                expected=expected, armature=armature.get("name")))
    return findings


# --- digests ---------------------------------------------------------

def skeleton_topology_digest(bones: dict) -> str:
    """Names and hierarchy. NO coordinates.

    IDENTITY grade, structural. Invariant under the entire arm
    redesign: two blends five stage-versions apart differ by up to
    113.024 mm and produce the same value here.
    """
    return digest({str(k): (v or {}).get("parent") for k, v in bones.items()})


def core_bone_set_digest(present, contract: dict) -> str:
    """The required core bones that are present, sorted.

    IDENTITY grade, and stable across the rebuild in a way
    `skeleton_topology_digest` is not: adding a twist bone re-parents
    its child and moves the topology digest, but leaves this one alone.
    """
    core = contract.get("core_bones") or {}
    required = list(core.get("required") or [])
    required += list((core.get("character_bones") or {}).get("required") or [])
    return digest(sorted(set(required) & set(present)))


def armature_rest_digest(bones: dict, quantum_mm: float = 0.01) -> str:
    """Coordinates, quantised. PROVENANCE ONLY — never an identity test.

    A version pin: use it to say WHICH BUILD this is, never WHO it is.

    The quantum lowers sensitivity to float noise; it does not remove
    it, and that is measured. Nudging every coordinate of the 59-bone
    rig changed 1 of 354 quantised components at 1e-9 m, 4 at 1e-8, 7 at
    1e-7 and 25 at 1e-6 — the digest differed in all four cases. Any
    coordinate near a quantisation boundary crosses it under an
    arbitrarily small perturbation, and 354 components give that plenty
    of chances. So this is not a dependable EQUALITY test either: it
    answers "is this byte-for-byte the build I recorded?" and nothing
    softer.
    """
    def q(vec):
        return [round(float(c) * 1000.0 / quantum_mm) for c in vec or []]

    return digest({
        str(name): {
            "head": q(row.get("head")),
            "tail": q(row.get("tail")),
            "parent": row.get("parent"),
        }
        for name, row in bones.items()
    })


# --- reading the repo's own evidence ---------------------------------

def from_inventory(data: dict) -> list:
    """Objects from a p0_inventory.json evidence capture.

    The two captures on disk use two different shapes -- `armature`
    holding one dict and `objects` a list (z-blender-1), versus
    `armatures` and `objects` both keyed by name (z-shoulder-1). Both
    are real evidence, so both are read rather than one being declared
    the format and the other reformatted.
    """
    objects = []

    raw = data.get("objects")
    if isinstance(raw, dict):
        rows = [dict(v, name=k) for k, v in raw.items()]
    else:
        rows = [dict(o) for o in raw or []]
    for row in rows:
        kind = str(row.get("type") or "MESH").upper()
        if kind != "MESH":
            continue
        objects.append({
            "name": row.get("name"),
            "type": "MESH",
            "vertices": row.get("vertices", row.get("verts")),
            "vertex_groups": _vgroups(row),
        })

    arms = data.get("armatures")
    if isinstance(arms, dict):
        pairs = list(arms.items())
    else:
        one = data.get("armature") or {}
        pairs = [(one.get("name"), one)] if one else []
    for name, row in pairs:
        objects.append({
            "name": name or (row or {}).get("name"),
            "type": "ARMATURE",
            "bones": (row or {}).get("bones") or {},
        })
    return objects


def _vgroups(row: dict):
    """Vertex groups, only when the capture actually listed them.

    z-blender-1 records `vgroups` as an integer COUNT. A count is not a
    list of names, and turning one into the other would invent data --
    so this returns None and the Ring check simply has nothing to look
    at for that capture, which is the honest answer.
    """
    groups = row.get("vertex_groups")
    return list(groups) if isinstance(groups, list) else None


def canonical_identity_record(objects, avatar_id, contract) -> str:
    """The canonical JSON a caller can hash to bind a result."""
    result = assert_avatar(objects, avatar_id, contract=contract)
    return canonical_json({
        "avatar_id": result["avatar_id"],
        "ok": result["ok"],
        "digests": result["digests"],
        "findings": [f["code"] for f in result["findings"]],
    })
