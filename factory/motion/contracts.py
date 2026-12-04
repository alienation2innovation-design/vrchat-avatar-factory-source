"""Load, validate and HASH the anatomy and motion contracts.

WHY A HASH AND NOT JUST AN ID. A certificate that names
`lord-zyvrax@1.0.0` names a moving target: the file can be edited
after the certificate is issued and the certificate would still look
right. So every certificate carries the contract's canonical-JSON
sha256 as well as its id, and re-reading an old certificate means
re-reading the contract it was actually issued against.

WHY THE UNMAPPED SLOTS ARE CITED AND NOT COPIED. `manifests/<id>.json`
already carries `rig.unmapped_bones`, and Unity is driven from the
manifest. A second copy in the contract is a second thing to keep in
step, and the copy that drifts is the one nobody is looking at. So the
contract carries a JSON-pointer CITATION plus an `expected_count`, the
loader resolves the citation against the real manifest, and a count
that no longer matches is a refusal rather than a silent divergence.

WHY ANATOMY IS RESOLVED HERE AND NOT IN A CONSTANT. `lb_correct`'s
`common.py` hard-codes `DIGITS = ("Thumb", "Index", "Middle",
"Little")` with a comment saying no correction adds a fifth. That
comment is right about Zyvrax and useless about the next avatar. Here
the digits come from the contract, so a five-finger archetype and a
three-digit archetype both work without a code branch -- which the
tests demonstrate rather than claim.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ANATOMY_SCHEMA = "af-anatomy-contract-1.schema.json"
MOTION_SCHEMA = "af-motion-contract-1.schema.json"

#: Where authored contracts live. Committed and reviewed; never
#: generated, never inferred from a mesh.
ANATOMY_DIR = Path("contracts") / "anatomy"
MOTION_DIR = Path("contracts") / "motion"
BODY_DIR = Path("contracts") / "bodies"


class ContractError(Exception):
    """A contract that cannot be trusted. The run stops.

    Carries `problems` so a caller can report every violation at once
    -- the same all-errors-at-once discipline `factory validate` uses.
    """

    def __init__(self, message, path=None, problems=None):
        super().__init__(message)
        self.path = str(path) if path else None
        self.problems = list(problems or [])


def canonical_json(data) -> str:
    """One serialisation, so one hash. Sorted keys, no incidental
    whitespace, UTF-8 escapes off so the bytes are the text."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def digest(data) -> str:
    """The canonical-JSON sha256 a certificate binds itself to."""
    return hashlib.sha256(
        canonical_json(data).encode("utf-8")).hexdigest()


def _load_json(path: Path):
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ContractError(f"cannot read {path}: {exc}", path) from exc
    except ValueError as exc:
        raise ContractError(f"{path} is not JSON: {exc}", path) from exc


#: Set when a contract was loaded without `jsonschema` present. Read
#: by `loaded_structurally()` so a caller can say so in a report.
_STRUCTURAL_ONLY = set()


def validate_against(data, schema_name: str, repo_root, path=None):
    """Schema validation, reporting EVERY violation, not the first.

    FALLS BACK TO A STRUCTURAL CHECK WHEN `jsonschema` IS ABSENT, and
    says which happened. Blender ships its own Python and does not
    have it, so a Blender-side harness that needed the full validator
    could not read a contract at all -- and a harness that cannot read
    the contract goes back to hard-coding the anatomy, which is the
    thing all of this exists to stop.

    `factory.avatar.manifest` already made this call for the build
    manifest and argued it in the same words: a document that cannot
    be checked at all is worse than one checked for shape, but it has
    to say which it got.
    """
    schema_path = Path(repo_root) / "schema" / schema_name
    schema = _load_json(schema_path)
    try:
        import jsonschema
    except ImportError:
        problems = _structural(data, schema)
        if problems:
            raise ContractError(
                f"{path or schema_name} violates {schema_name} "
                f"(structural check only: jsonschema is not installed "
                f"in this interpreter)", path, problems)
        _STRUCTURAL_ONLY.add(str(path or schema_name))
        return data

    validator = jsonschema.Draft202012Validator(schema)
    problems = [
        f"{'/'.join(str(p) for p in error.absolute_path) or '<root>'}"
        f": {error.message}"
        for error in sorted(validator.iter_errors(data),
                            key=lambda e: list(e.absolute_path))
    ]
    if problems:
        raise ContractError(
            f"{path or schema_name} violates {schema_name}",
            path, problems)
    _STRUCTURAL_ONLY.discard(str(path or schema_name))
    return data


def _structural(data, schema) -> list:
    """Required keys and unknown keys, without jsonschema.

    Shallow on purpose. It is not pretending to be the validator; it
    is catching the two mistakes that make a contract unusable rather
    than merely wrong, and `loaded_structurally()` tells a caller that
    is all it got.
    """
    problems = []
    if not isinstance(data, dict):
        return ["the contract must be an object"]
    for key in schema.get("required", []):
        if key not in data:
            problems.append(f"missing required key: {key}")
    known = set(schema.get("properties") or {})
    if known and schema.get("additionalProperties") is False:
        for key in sorted(set(data) - known):
            problems.append(f"unknown key: {key}")
    return problems


def loaded_structurally(path=None) -> bool:
    """Was this contract read WITHOUT the full validator?

    A caller writing a report should say so: it is the difference
    between "this contract is valid" and "this contract has the right
    keys and nobody checked the values".
    """
    if path is None:
        return bool(_STRUCTURAL_ONLY)
    return str(path) in _STRUCTURAL_ONLY


def resolve_pointer(document, pointer: str):
    """RFC 6901 JSON pointer, enough of it for a contract citation."""
    node = document
    if pointer in ("", "/"):
        return node
    for raw in pointer.lstrip("/").split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            try:
                node = node[int(token)]
            except (ValueError, IndexError):
                return None
        elif isinstance(node, dict):
            if token not in node:
                return None
            node = node[token]
        else:
            return None
    return node


def resolve_cite(repo_root, cite: str):
    """`path#/json/pointer` -> the value, read from the real file."""
    file_part, _, pointer = str(cite).partition("#")
    document = _load_json(Path(repo_root) / file_part)
    return resolve_pointer(document, pointer)


class AnatomyContract:
    """What this avatar's body actually is."""

    def __init__(self, data: dict, path=None, repo_root=None):
        self.data = data
        self.path = str(path) if path else None
        self.repo_root = Path(repo_root) if repo_root else None
        self.digest = digest(data)
        #: How the name this was loaded under reached this file
        #: (`resolve_anatomy_id`), or None when loaded by path alone.
        self.resolution = None

    # -- identity -----------------------------------------------------
    @property
    def contract_id(self) -> str:
        return self.data["contract_id"]

    @property
    def version(self) -> str:
        return self.data["version"]

    @property
    def avatar_id(self) -> str:
        return self.data["avatar_id"]

    @property
    def kind(self) -> str:
        return self.data["kind"]

    @property
    def motion_archetype(self) -> str:
        return self.data["motion_archetype"]

    # -- anatomy ------------------------------------------------------
    @property
    def sides(self) -> tuple:
        return tuple(self.data["hands"]["sides"])

    def digits(self, side=None) -> tuple:
        """The PHYSICAL digits, in contract order.

        `physical: false` is not a thing this returns: a digit that
        does not exist in the mesh is not a digit any measurement can
        be taken on. It stays in the contract so the reason it is
        absent is written down.
        """
        out = []
        for digit in self.data["hands"]["digits"]:
            if not digit.get("physical", True):
                continue
            if side is not None and "sides" in digit:
                if side not in digit["sides"]:
                    continue
            out.append(digit["name"])
        return tuple(out)

    def joints(self, digit_name: str) -> tuple:
        for digit in self.data["hands"]["digits"]:
            if digit["name"] == digit_name:
                return tuple(digit["joints"])
        raise ContractError(
            f"{self.contract_id} declares no digit named "
            f"{digit_name!r}; it declares {list(self.digits())}",
            self.path)

    def digit_bones(self, side=None) -> tuple:
        """Every rig bone the declared digits resolve to."""
        out = []
        for want_side in (self.sides if side is None else (side,)):
            for digit in self.data["hands"]["digits"]:
                if not digit.get("physical", True):
                    continue
                if "sides" in digit and want_side not in digit["sides"]:
                    continue
                template = digit.get("bone_name") or "{side}{name}{joint}"
                for joint in digit["joints"]:
                    out.append(template.format(
                        side=want_side, name=digit["name"], joint=joint))
        return tuple(out)

    def humanoid_slots(self, side=None) -> tuple:
        """The Humanoid slots the declared digits MAP to.

        A physical digit whose `humanoid_slot` is null contributes
        nothing here and is not an error: it is a digit that exists
        and is deliberately not driven by the Humanoid rig.
        """
        out = []
        for want_side in (self.sides if side is None else (side,)):
            for digit in self.data["hands"]["digits"]:
                if not digit.get("physical", True):
                    continue
                if "sides" in digit and want_side not in digit["sides"]:
                    continue
                template = digit.get("humanoid_slot")
                if not template:
                    continue
                for joint in digit["joints"]:
                    out.append(template.format(
                        side=want_side, name=digit["name"], joint=joint))
        return tuple(out)

    def digit_spec(self, digit_name: str) -> dict:
        for digit in self.data["hands"]["digits"]:
            if digit["name"] == digit_name:
                return digit
        raise ContractError(
            f"{self.contract_id} declares no digit named "
            f"{digit_name!r}", self.path)

    def opposability(self, digit_name: str) -> dict:
        """What is CLAIMED, and the evidence behind it.

        `measured` carries its numbers. q10 measured Zyvrax's digits
        at Thumb 49.34 / Index 42.70 / Middle 57.90 / Little 49.34 mm
        -- thumb and little exactly equal, thumb not the shortest.
        That is a parallel four-digit paw, and it is a fact with a
        number behind it rather than an assumption.
        """
        digit = self.digit_spec(digit_name)
        return {"digit": digit_name,
                "declared": digit.get("opposable"),
                "evidence": digit.get("opposability_evidence")}

    def stature(self) -> dict:
        """What counts as this avatar's HEIGHT, and what does not.

        Declared rather than inferred from a bounding box. `c9_verify`
        took the maximum Z of the body mesh and called it `skull_top`;
        on a feline that is an EAR TIP, and 158.9mm of ears in the
        denominator moved biacromial/stature from 0.29495 to 0.27028 --
        across the 0.28 limit, from FAIL to PASS.

        An avatar that declares nothing gets `datum: mesh_top` and an
        empty exclusion list, which is the honest default: it says the
        bounding box was used and that nobody has ruled on whether
        anything sits above the head.
        """
        block = self.data.get("stature")
        if not block:
            return {"declared": False, "datum": "mesh_top",
                    "excludes": (),
                    "why": ("this contract declares no stature datum, "
                            "so the bounding box is used and nothing "
                            "is excluded from it. On an avatar with "
                            "ears, horns or a crest that is wrong, "
                            "and only the contract can say.")}
        return {"declared": True,
                "datum": block["datum"],
                "excludes": tuple(block.get("excludes") or ()),
                "crown_m": block.get("crown_m"),
                "mesh_top_m": block.get("mesh_top_m"),
                "measured_by": block.get("measured_by"),
                "why": block.get("why")}

    def stature_m(self):
        """The number a stature-normalised ratio divides by."""
        block = self.stature()
        if block["datum"] == "crown" and block.get("crown_m"):
            return float(block["crown_m"])
        if block.get("mesh_top_m"):
            return float(block["mesh_top_m"])
        return None

    def arm_chain(self, side: str) -> dict:
        for chain in self.data.get("arm_chains") or []:
            if chain["side"] == side:
                return chain
        raise ContractError(
            f"{self.contract_id} declares no arm chain for side "
            f"{side!r}", self.path)

    # -- the cited lists ----------------------------------------------
    def unmapped_slots(self, repo_root=None) -> tuple:
        """Resolved from the MANIFEST, then cross-checked.

        The contract supplies the reason and the expected count; the
        manifest supplies the list. A mismatch is a refusal, because a
        slot that quietly appeared or disappeared is exactly the drift
        the citation exists to catch.
        """
        root = Path(repo_root or self.repo_root or ".")
        block = self.data["unmapped_slots"]
        found = resolve_cite(root, block["cite"])
        if found is None:
            raise ContractError(
                f"{self.contract_id}: unmapped_slots.cite "
                f"{block['cite']!r} resolves to nothing", self.path)
        if not isinstance(found, list):
            raise ContractError(
                f"{self.contract_id}: unmapped_slots.cite "
                f"{block['cite']!r} is not a list", self.path)
        if len(found) != block["expected_count"]:
            raise ContractError(
                f"{self.contract_id}: the contract expects "
                f"{block['expected_count']} intentionally-unmapped "
                f"slots, the manifest now lists {len(found)} "
                f"({found}). One of the two moved; a human decides "
                f"which.", self.path)
        return tuple(found)

    def viewpoint(self, repo_root=None) -> dict:
        """The declared viewpoint AND the space it is declared in.

        Both, always, and never one without the other. `view_position`
        `[0, -0.106327, 1.613712]` is a perfectly good Blender triple
        and an eye 106mm below the floor when read as Unity, and the
        difference between those two readings is the whole defect.
        """
        block = self.data.get("viewpoint")
        if not block:
            return {"declared": False}
        root = Path(repo_root or self.repo_root or ".")
        value = resolve_cite(root, block["cite"])
        space = block["space"]
        if block.get("space_cite"):
            found = resolve_cite(root, block["space_cite"])
            if found is not None:
                space = found
        return {"declared": True,
                "value": value,
                "space": space,
                "declared_space": block["space"],
                "cite": block["cite"],
                "space_cite": block.get("space_cite")}


class MotionContract:
    """Which sweeps must run and which gates must be green."""

    def __init__(self, data: dict, path=None):
        self.data = data
        self.path = str(path) if path else None
        self.digest = digest(data)

    @property
    def contract_id(self) -> str:
        return self.data["contract_id"]

    @property
    def version(self) -> str:
        return self.data["version"]

    @property
    def required_sweeps(self) -> tuple:
        return tuple(self.data.get("required_sweeps") or ())

    @property
    def optional_sweeps(self) -> tuple:
        return tuple(self.data.get("optional_sweeps") or ())

    @property
    def required_gates(self) -> tuple:
        return tuple(self.data.get("required_gates") or ())

    @property
    def compatibility_profiles(self) -> tuple:
        return tuple(self.data.get("compatibility_profiles") or ())

    @property
    def directions(self) -> tuple:
        return tuple(self.data.get("directions")
                     or ("lateral", "forward", "overhead",
                         "cross_body", "to_chest"))

    @property
    def marginal_fraction(self) -> float:
        return float(self.data.get("marginal_fraction", 0.02))

    def gate_set(self, library=None):
        from factory.motion.gates import GateSet
        return GateSet.from_contract(self.data, library=library)

    def applies_to(self, anatomy: AnatomyContract) -> bool:
        return anatomy.kind in (self.data.get("applies_to") or ())


# --------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------

def _literal_anatomy_path(repo_root, avatar_id: str) -> Path:
    return Path(repo_root) / ANATOMY_DIR / f"{avatar_id}.json"


def resolve_anatomy_id(repo_root, token) -> dict:
    """Which avatar's anatomy contract governs `token`, and how we know.

    A MANIFEST'S `avatar.id` IS NOT THE ANATOMY CONTRACT'S NAME. It is
    a record of which manifest this is; reading it as "the avatar whose
    anatomy is declared under that name" is the record_not_live class
    `avatar_id_read_as_the_anatomy_contract_name`. Measured 2026-09-27:
    `certify-motion lord-z-replay-r1 --candidate <sha>` was BLOCKED with
    "no anatomy contract at contracts/anatomy/lord-z-replay-r1.json"
    while the lineage is a verification build of PRODUCT lord-z, whose
    contract exists and whose identity contract already joins the
    product's names.

    THE ORDER IS LITERAL FIRST, THEN THE IDENTITY CONTRACT, the same
    order `identity.find_contract` uses. `lord-zyvrax` has its own
    four-digit contract AND is an alias the identity contract joins to
    product lord-z; the literal file must keep winning or the Zyvrax
    archetype would silently load the five-digit contract. Only a token
    with NO contract of its own is asked of `identity.resolve_product`,
    and only a token that contract CLAIMS (an alias, a release variant
    such as `lord-z-v1`, a recorded misspelling) resolves to the
    product. An unclaimed token resolves to nothing; a token the
    identity contract lists under `not_an_avatar_id` (a lineage id, a
    campaign id) is refused there and stays refused here.

    Returns `{"requested", "avatar_id" (None when unresolved),
    "matched_as", "path", "why"}`. `path` is the contract the caller
    should load -- the literal path when nothing better is known, so a
    refusal still names the file that was looked for.
    """
    repo_root = Path(repo_root)
    literal = _literal_anatomy_path(repo_root, token)
    if token is None:
        return {"requested": None, "avatar_id": None, "matched_as": None,
                "path": literal, "why": "no avatar id was given"}
    if literal.is_file():
        return {"requested": token, "avatar_id": str(token),
                "matched_as": "literal", "path": literal,
                "why": "a contract of this exact name exists"}
    # Imported here: `factory.avatar.identity` imports this module.
    from factory.avatar import identity as identity_mod
    try:
        found = identity_mod.resolve_product(repo_root, token)
    except identity_mod.IdentityError as exc:
        return {"requested": token, "avatar_id": None,
                "matched_as": "refused", "path": literal, "why": str(exc)}
    if found.get("matched_as") == "unclaimed" or not found.get("product_id"):
        return {"requested": token, "avatar_id": None,
                "matched_as": "unclaimed", "path": literal,
                "why": (f"no anatomy contract is named {token!r} and no "
                        f"identity contract claims the name")}
    product = found["product_id"]
    return {"requested": token, "avatar_id": product,
            "matched_as": found["matched_as"],
            "path": _literal_anatomy_path(repo_root, product),
            "identity_contract": found.get("contract_path"),
            "why": (f"{token!r} is a {found['matched_as']} of product "
                    f"{product!r} in {found.get('contract_path')}")}


def anatomy_path(repo_root, avatar_id: str) -> Path:
    """The anatomy contract `avatar_id` resolves to (see
    `resolve_anatomy_id`): its own file when one exists, its product's
    when the identity contract claims the name, and otherwise the
    literal path -- which does not exist, and says so when loaded."""
    return resolve_anatomy_id(repo_root, avatar_id)["path"]


def motion_path(repo_root, contract_id: str) -> Path:
    return Path(repo_root) / MOTION_DIR / f"{contract_id}.json"


def load_anatomy(repo_root, avatar_id=None, path=None
                 ) -> AnatomyContract:
    """Load the anatomy contract for `avatar_id`, or the one at `path`.

    `avatar_id` is resolved through `resolve_anatomy_id`, and the
    contract's own `avatar_id` is compared against the RESOLVED product,
    never against the raw token: `lord-z-v1` loads `lord-z.json`, which
    declares `lord-z`, and that is agreement. A contract declaring a
    different product than the token resolves to refuses. When `path`
    is given with a token nothing claims (a manifest's declared
    `rig.anatomy_contract` for a lineage that is not its own product),
    the declared path is the only join there is, and it is loaded
    without a cross-check because there is nothing honest to check it
    against.
    """
    repo_root = Path(repo_root)
    resolved = resolve_anatomy_id(repo_root, avatar_id) \
        if avatar_id else None
    path = Path(path) if path else resolved["path"]
    if not path.is_file():
        note = ""
        if resolved and resolved["matched_as"] == "refused":
            note = f" ({resolved['why']})"
        raise ContractError(
            f"no anatomy contract at {path}. An avatar without a "
            f"declared anatomy cannot be motion-certified: the gates "
            f"would have to assume a body, and assuming a five-finger "
            f"human hand is the thing this file exists to stop.{note}",
            path)
    data = _load_json(path)
    validate_against(data, ANATOMY_SCHEMA, repo_root, path)
    contract = AnatomyContract(data, path=path, repo_root=repo_root)
    contract.resolution = resolved
    expected = resolved["avatar_id"] if resolved else None
    if expected is not None and contract.avatar_id != expected:
        via = ("" if expected == avatar_id
               else f" (which resolves to product {expected!r})")
        raise ContractError(
            f"{path} declares avatar_id {contract.avatar_id!r} but "
            f"was loaded as {avatar_id!r}{via}", path)
    _check_anatomy_semantics(contract)
    return contract


def _check_anatomy_semantics(contract: AnatomyContract):
    """The rules a JSON schema cannot state."""
    problems = []
    data = contract.data
    sides = set(data["hands"]["sides"])
    seen = set()
    for digit in data["hands"]["digits"]:
        name = digit["name"]
        if name in seen:
            problems.append(f"digit {name!r} is declared twice")
        seen.add(name)
        extra = set(digit.get("sides") or ()) - sides
        if extra:
            problems.append(
                f"digit {name!r} names sides the hand set does not "
                f"have: {sorted(extra)}")
        if digit.get("opposable") == "measured" \
                and not digit.get("opposability_evidence"):
            problems.append(
                f"digit {name!r} claims opposability was MEASURED and "
                f"carries no evidence; 'measured' without a number is "
                f"an assumption with a better name")
        if not digit.get("physical", True) and digit.get("humanoid_slot"):
            problems.append(
                f"digit {name!r} is not physical but maps a Humanoid "
                f"slot; no code may invent a bone to fill a slot")
    for chain in data.get("arm_chains") or []:
        if chain["side"] not in sides:
            problems.append(
                f"arm chain for side {chain['side']!r} has no matching "
                f"hand side")
    if problems:
        raise ContractError(
            f"{contract.path} is schema-valid but not coherent",
            contract.path, problems)


def load_motion(repo_root, contract_id=None, path=None
                ) -> MotionContract:
    repo_root = Path(repo_root)
    path = Path(path) if path else motion_path(repo_root, contract_id)
    if not path.is_file():
        raise ContractError(
            f"no motion contract at {path}", path)
    data = _load_json(path)
    validate_against(data, MOTION_SCHEMA, repo_root, path)
    contract = MotionContract(data, path=path)
    if contract_id and contract.contract_id != contract_id:
        raise ContractError(
            f"{path} declares contract_id {contract.contract_id!r} "
            f"but was loaded as {contract_id!r}", path)
    # Build the gate set eagerly: a contract that names a gate nobody
    # defines must fail at LOAD time, not at certification time when
    # the missing rule looks like a rule that passed.
    contract.gate_set()
    return contract


def load_pair(repo_root, avatar_id: str, declared_path=None):
    """The anatomy contract and the motion contract it references.

    Refuses the mismatch outright: a motion contract written for
    humanoids has no business certifying a non-humanoid, and the
    failure mode if it did would be a green certificate.

    `declared_path` is a manifest's `rig.anatomy_contract`, which the
    manifest schema documents as how "a lineage that is not its own
    product (a replay candidate) names its product's contract". It is
    loaded as `avatar_id`'s contract and cross-checked against whatever
    product the name resolves to (`load_anatomy`).
    """
    anatomy = load_anatomy(repo_root, avatar_id, path=declared_path)
    motion = load_motion(repo_root, anatomy.motion_archetype)
    if not motion.applies_to(anatomy):
        raise ContractError(
            f"anatomy {anatomy.contract_id!r} is kind "
            f"{anatomy.kind!r}, which motion archetype "
            f"{motion.contract_id!r} does not apply to "
            f"({motion.data.get('applies_to')})", anatomy.path)
    return anatomy, motion


def binding(anatomy: AnatomyContract, motion: MotionContract) -> dict:
    """What a certificate records so it can be re-read later."""
    return {
        "anatomy_contract": {
            "id": anatomy.contract_id,
            "version": anatomy.version,
            "kind": anatomy.kind,
            "sha256": anatomy.digest,
            "path": anatomy.path,
        },
        "motion_contract": {
            "id": motion.contract_id,
            "version": motion.version,
            "sha256": motion.digest,
            "path": motion.path,
        },
    }
