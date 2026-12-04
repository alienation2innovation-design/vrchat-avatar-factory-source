"""The Wrap stage: an operator packet out, a verified return back.

FACEFORM WRAP IS AN INTERACTIVE HUMAN TOOL AND THIS MODULE DOES NOT
DRIVE IT. There is no GUI automation here, no launch, no install, no
sign-in and no spend. `prepare_wrap_attempt` writes a packet naming
exactly what to open, what to wrap to, which landmarks and exclusions
apply, what must be preserved and where to export; a person does the
work; `verify_wrap_return` reads what came back. The technology
registry caps `faceform-wrap` at RESEARCH with its licence blocks
UNVERIFIED, so a probe of it is `LICENSE_ACTION_REQUIRED` by
construction and this module never runs one.

HOST-SIDE ONLY. Nothing here imports the Blender Python module, opens
a `.blend` or launches Blender. The canonical importer is the
Blender-side script and it runs under the existing capacity-one writer
lease.

THREE REFUSALS CARRY THIS MODULE, and two of them are this repository's
own recorded failures rather than hypotheticals.

*MIRRORED LANDMARKS.* The original Left thumb extraction reported
`flood_fill_ok: false`, substituted a 49.34 mm length borrowed from the
other digits, and that fabricated digit was MIRRORED ONTO THE RIGHT.
Nothing refused it. So landmark data that is identical across sides is
refused here as not SIDE-SPECIFIC, and so is a side that carries no
landmarks at all -- an absent side gets its anatomy from the other one,
which is the same failure wearing a different shape.

*AN UNDECLARED TOPOLOGY CHANGE.* Wrap MOVES vertices; that is the whole
point, and it is not a topology change. A changed vertex count, a
changed polygon index stream or a changed vertex ORDER is, and each one
silently invalidates every rig weight, UV and shape key bound to the
base by index. A `PRESERVED` return is therefore compared against the
base's computed topology identity -- never against a digest the return
merely claims. A `DECLARED_REPLACEMENT` is allowed, but it must carry
its new identity and the returned bytes must agree with it.

*A VERIFICATION READ AS AN APPROVAL.* Passing returns
`VERIFIED_FOR_ZBRUSH_HANDOFF` and `VISUAL_REVIEW_REQUIRED` together. A
machine can prove files exist and digests match; it cannot claim Gary
saw the result, and Wrap output is a candidate for sculpting, not an
approved avatar.

THE RULES ARE DATA. `contracts/dcc/wrap-return-requirements.json`
declares the required roles, the preservation rules and the excluded
surfaces. This module reads that file rather than keeping a second
private copy of it.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from factory.dcc.attempts import (AttemptRecord, create_attempt, read_attempt,
                                  verify_return)
from factory.dcc.exchange import (ExchangeRecord, read_exchange_record,
                                  repo_relative, verify_exchange,
                                  write_json_exclusive)
from factory.dcc.model import DccContractError, TopologyMode
from factory.dcc.schema import REPO_ROOT

#: The capability key in `config/dcc-tools.toml` and the technology id
#: in `assets/TECHNOLOGY.json`. One name, so a packet cannot be
#: prepared from an exchange addressed to a different application.
CAPABILITY = "faceform-wrap"

#: What a passing verification says, and the most it may ever say.
VERDICT = "VERIFIED_FOR_ZBRUSH_HANDOFF"
VISUAL_APPROVAL = "VISUAL_REVIEW_REQUIRED"

PACKET_NAME = "operator-packet.json"
PACKET_SCHEMA = "af-dcc-wrap-packet/1"
EXPORT_PATH = "return/wrapped-organic.obj"
DECLARED_TOPOLOGY_ROLE = "declared_topology"

#: A contract rule is exercised only when somebody RATIFIED it. The
#: `declared_topology` convention was proposed inside a worker lane and
#: answered in a commit message; neither is a ratification, so the rule
#: sits at PROPOSED_NOT_RATIFIED and the check below refuses rather than
#: runs. A proposal that executes is indistinguishable from a decision.
RATIFIED = "RATIFIED"

REQUIREMENTS_PATH = (REPO_ROOT / "contracts" / "dcc"
                     / "wrap-return-requirements.json")

#: The exchange roles a Wrap packet cannot be built without. Spelled
#: out here AND in the contract; `test_required_exchange_roles_match_
#: the_contract` refuses the pair drifting apart.
REQUIRED_ROLES = frozenset({
    "target_mesh", "base_mesh", "landmarks", "exclusion_masks",
    "protected_interfaces", "cameras", "target_board",
})

#: Surfaces the organic fit may not absorb. A garment, an eye or a
#: tooth pulled into the body mesh is how a separable item stops being
#: an item -- PC1 delivered six meshes and not one garment, and this is
#: the refusal that keeps that from happening again by accident.
EXCLUDED_FROM_ORGANIC_FIT = ("eyes", "teeth", "tongue", "garments",
                             "jewellery", "props")

#: How many millimetres one exchange unit is worth. Used only to turn
#: the contract's protected-interface tolerance into model units; the
#: shipped tolerance is 0.0, which means EXACT.
MM_PER_UNIT = {"METERS": 1000.0, "CENTIMETERS": 10.0}

LEFT, RIGHT, CENTER = "LEFT", "RIGHT", "CENTER"
_SIDE_PREFIXES = {LEFT: ("left_", "left-", "l_", "l-"),
                  RIGHT: ("right_", "right-", "r_", "r-")}
_SIDE_SUFFIXES = {LEFT: ("_left", "-left", "_l", "-l", ".l"),
                  RIGHT: ("_right", "-right", "_r", "-r", ".r")}


@dataclass(frozen=True)
class OperatorPacket:
    """One prepared, isolated Wrap attempt and the human's brief.

    `instructions` is exactly the JSON written at `path`. There is no
    second, richer in-memory form: the operator reads the file, and a
    packet that said something the file does not would be a briefing
    nobody received.
    """

    attempt: AttemptRecord
    path: Path
    instructions: dict


# -------------------------------------------------------- the contract


@lru_cache(maxsize=1)
def load_requirements() -> dict:
    """The Wrap acceptance rules, as committed data."""
    if not REQUIREMENTS_PATH.is_file():
        raise DccContractError(
            f"the Wrap return requirements are missing: "
            f"{REQUIREMENTS_PATH}; the rules are data and the adapter "
            f"does not carry a private copy of them")
    return json.loads(REQUIREMENTS_PATH.read_text(encoding="utf-8"))


def _preservation_rule(mode: str) -> dict:
    rules = load_requirements()["preservation_rules"]
    try:
        return rules[mode]
    except KeyError:
        raise DccContractError(
            f"no preservation rule is declared for topology_mode "
            f"{mode!r}; the declared modes are "
            f"{sorted(TopologyMode)}") from None


# ----------------------------------------------------- Wavefront OBJ


def _read_obj(path) -> dict:
    """Parse the open interchange format into topology and points.

    Only what this module judges: vertex coordinates in file order,
    polygon vertex-index tuples in file order, and object names. No
    normals, no UVs, no materials -- a difference in those is not a
    difference in topology and must not be reported as one.
    """
    source = Path(path)
    if source.suffix.lower() != ".obj":
        raise DccContractError(
            f"the wrapped organic mesh must be a Wavefront OBJ so the "
            f"host can read its topology without an application: "
            f"{source.name}")
    if not source.is_file():
        raise DccContractError(f"mesh file does not exist: {source}")

    vertices: list[tuple[float, ...]] = []
    faces: list[tuple[int, ...]] = []
    objects: list[str] = []
    for number, raw in enumerate(
            source.read_text(encoding="utf-8", errors="replace").splitlines(),
            start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        head, _, rest = line.partition(" ")
        if head == "v":
            fields = rest.split()
            if len(fields) < 3:
                raise DccContractError(
                    f"{source.name} line {number}: a vertex needs three "
                    f"coordinates")
            try:
                vertices.append(tuple(float(f) for f in fields[:3]))
            except ValueError:
                raise DccContractError(
                    f"{source.name} line {number}: unreadable vertex "
                    f"coordinate") from None
        elif head == "f":
            indices: list[int] = []
            for token in rest.split():
                try:
                    value = int(token.split("/")[0])
                except ValueError:
                    raise DccContractError(
                        f"{source.name} line {number}: unreadable face "
                        f"index {token!r}") from None
                if value < 0:
                    value = len(vertices) + 1 + value
                if not 1 <= value <= len(vertices):
                    raise DccContractError(
                        f"{source.name} line {number}: face vertex index "
                        f"{value} is out of range for {len(vertices)} "
                        f"vertices")
                indices.append(value)
            if len(indices) < 3:
                raise DccContractError(
                    f"{source.name} line {number}: a polygon needs at "
                    f"least three vertices")
            faces.append(tuple(indices))
        elif head == "o":
            objects.append(rest.strip())

    if not vertices:
        raise DccContractError(
            f"{source.name} declares no vertices; an empty export is a "
            f"failed export, not a returned mesh")
    if not faces:
        raise DccContractError(
            f"{source.name} declares no polygons; a point cloud is not a "
            f"wrapped surface")
    return {"vertices": vertices, "faces": faces,
            "objects": tuple(objects)}


def topology_identity(path) -> dict:
    """Vertex count, polygon count and a digest of the index stream.

    DELIBERATELY BLIND TO COORDINATES. Wrap's whole job is to move
    vertices onto the target, so a position difference is the expected
    result and must not read as a topology change. What the digest DOES
    see is the polygon index stream in file order, which changes if a
    polygon changed OR if the vertices were reordered and renumbered --
    the second being invisible to a coordinate comparison and fatal to
    anything bound by index.
    """
    mesh = _read_obj(path)
    canonical = "\n".join(
        [PACKET_SCHEMA.replace("packet", "topology"),
         f"vertices {len(mesh['vertices'])}"]
        + [" ".join(str(index) for index in face) for face in mesh["faces"]]
    ) + "\n"
    return {
        "vertex_count": len(mesh["vertices"]),
        "polygon_count": len(mesh["faces"]),
        "topology_sha256": hashlib.sha256(
            canonical.encode("utf-8")).hexdigest(),
        "object_names": tuple(mesh["objects"]),
    }


def object_names(path) -> tuple:
    """The named objects inside one OBJ, in file order."""
    return _read_obj(path)["objects"]


# ------------------------------------------------------------- roles


def require_roles(exchange: ExchangeRecord, roles) -> None:
    """Refuse an exchange that does not carry every named role."""
    present = {row.role for row in exchange.artifacts}
    missing = sorted(set(roles) - present)
    if missing:
        raise DccContractError(
            f"the Wrap exchange is missing required role(s): "
            f"{missing}; a packet cannot name a file the operation "
            f"never declared")


def _require_return_roles(document: dict, roles) -> dict:
    by_role = {row["role"]: row for row in document["artifacts"]}
    missing = sorted(set(roles) - set(by_role))
    if missing:
        raise DccContractError(
            f"the Wrap return is missing required role(s): {missing}; "
            f"the acceptance rules are "
            f"{REQUIREMENTS_PATH.name}")
    return by_role


# --------------------------------------------------------- landmarks


def _side_and_base(name: str, declared) -> tuple[str, str]:
    """Which side a landmark belongs to, and its side-free base name."""
    if declared is not None:
        side = str(declared).strip().upper()
        if side not in (LEFT, RIGHT, CENTER):
            raise DccContractError(
                f"landmark {name!r} declares side {declared!r}; the "
                f"declared sides are {[LEFT, RIGHT, CENTER]}")
        return side, name
    lowered = name.strip().lower()
    for side in (LEFT, RIGHT):
        for prefix in _SIDE_PREFIXES[side]:
            if lowered.startswith(prefix):
                return side, lowered[len(prefix):]
        for suffix in _SIDE_SUFFIXES[side]:
            if lowered.endswith(suffix):
                return side, lowered[:-len(suffix)]
    return CENTER, lowered


def _landmark_rows(path: Path) -> list[dict]:
    if path.suffix.lower() != ".json":
        raise DccContractError(
            f"landmarks must be a JSON file the host can read without an "
            f"application: {path.name}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as problem:
        raise DccContractError(
            f"{path.name} is not valid JSON: {problem}") from None
    rows = document.get("landmarks") if isinstance(document, dict) else None
    if not isinstance(rows, list) or not rows:
        raise DccContractError(
            f"{path.name} declares no landmarks; Wrap without landmarks "
            f"has nothing to correspond")
    return rows


def refuse_mirrored_landmarks(exchange: ExchangeRecord) -> None:
    """Refuse borrowed anatomy: landmarks must be SIDE-SPECIFIC.

    Three shapes of the same failure. A side with no landmarks at all.
    A named pair whose two points are identical. And two sides whose
    whole point sets coincide, which is the same copy wearing different
    names. A mirrored pair has a negated cross-body coordinate, so
    genuine bilateral data never collides here.
    """
    path = exchange.file("landmarks")
    rows = _landmark_rows(path)

    by_side: dict[str, dict[str, tuple[float, ...]]] = {
        LEFT: {}, RIGHT: {}, CENTER: {}}
    for row in rows:
        if not isinstance(row, dict):
            raise DccContractError(
                f"{path.name}: each landmark must be a mapping, not "
                f"{type(row)}")
        name = str(row.get("name", "")).strip()
        if not name:
            raise DccContractError(
                f"{path.name}: every landmark needs a name")
        point = row.get("point")
        if not isinstance(point, list) or len(point) < 2:
            raise DccContractError(
                f"{path.name}: landmark {name!r} needs a point of at "
                f"least two coordinates")
        try:
            value = tuple(float(component) for component in point)
        except (TypeError, ValueError):
            raise DccContractError(
                f"{path.name}: landmark {name!r} has an unreadable "
                f"coordinate") from None
        side, base = _side_and_base(name, row.get("side"))
        if base in by_side[side]:
            raise DccContractError(
                f"{path.name}: landmark {base!r} is declared twice on the "
                f"{side} side")
        by_side[side][base] = value

    for side in (LEFT, RIGHT):
        if not by_side[side]:
            other = RIGHT if side == LEFT else LEFT
            raise DccContractError(
                f"{path.name} declares no {side} landmark while the "
                f"{other} side has {len(by_side[other])}; landmarks must "
                f"be side-specific, because a side with none takes its "
                f"anatomy from the other one")

    shared = sorted(set(by_side[LEFT]) & set(by_side[RIGHT]))
    identical = [base for base in shared
                 if by_side[LEFT][base] == by_side[RIGHT][base]]
    if identical:
        raise DccContractError(
            f"{path.name}: landmark(s) {identical} carry identical LEFT "
            f"and RIGHT data; landmarks must be side-specific, and "
            f"identical sides are borrowed anatomy rather than a "
            f"measurement of both")

    if sorted(by_side[LEFT].values()) == sorted(by_side[RIGHT].values()):
        raise DccContractError(
            f"{path.name}: the LEFT and RIGHT landmark point sets are "
            f"identical; landmarks must be side-specific, and this is one "
            f"side copied onto the other under different names")


# ------------------------------------------------------ the packet out


def prepare_wrap_attempt(repo_root, exchange_path, attempt_id, *,
                         operator=None) -> OperatorPacket:
    """Verify an exchange and brief a human. Nothing is launched.

    The exchange is re-read byte for byte first, then judged: right
    capability, every required role, side-specific landmarks. Only then
    is a fresh attempt opened, so a refused preparation leaves no
    half-open attempt namespace behind.
    """
    root = Path(repo_root).resolve()
    verify_exchange(root, exchange_path)
    exchange = read_exchange_record(root, exchange_path)

    declared_capability = exchange.manifest.get("tool_capability")
    if declared_capability != CAPABILITY:
        raise DccContractError(
            f"this exchange is addressed to {declared_capability!r} and "
            f"the Wrap adapter only prepares {CAPABILITY!r} operations")

    require_roles(exchange, REQUIRED_ROLES)
    refuse_mirrored_landmarks(exchange)

    requirements = load_requirements()
    attempt = create_attempt(root, exchange_path, CAPABILITY, attempt_id)

    instructions = {
        "schema": PACKET_SCHEMA,
        "capability": CAPABILITY,
        "attempt_id": attempt.attempt_id,
        "operator": operator,
        "operation_id": exchange.manifest["operation_id"],
        "avatar_id": exchange.manifest["avatar_id"],
        "candidate_id": exchange.manifest["candidate_id"],
        "coordinate_frame": exchange.manifest["coordinate_frame"],
        "units": exchange.manifest["units"],
        "exchange_path": attempt.exchange_path,
        "exchange_sha256": attempt.exchange_sha256,
        "attempt_path": repo_relative(root, attempt.path),

        "open": exchange.artifact("base_mesh").path,
        "wrap_to": exchange.artifact("target_mesh").path,
        "landmarks": exchange.artifact("landmarks").path,
        "exclude": exchange.artifact("exclusion_masks").path,
        "protected_interfaces":
            exchange.artifact("protected_interfaces").path,
        "cameras": exchange.artifact("cameras").path,
        "target_board": exchange.artifact("target_board").path,

        "must_preserve": ["vertex_count", "polygon_indices", "vertex_order"],
        "excluded_from_organic_fit": list(EXCLUDED_FROM_ORGANIC_FIT),
        "export": EXPORT_PATH,
        "required_return_roles": list(
            requirements["required_return_roles"]),
        "declared_replacement_role": DECLARED_TOPOLOGY_ROLE,

        "invocation": dict(requirements["invocation"]),
        "verdict_on_pass": VERDICT,
        "visual_approval_on_pass": VISUAL_APPROVAL,
        "not_granted": list(requirements["not_granted"]),
    }
    path = write_json_exclusive(attempt.path / PACKET_NAME, instructions)
    return OperatorPacket(attempt=attempt, path=path,
                          instructions=instructions)


# --------------------------------------------------- the return back


def _protected_interfaces(exchange: ExchangeRecord) -> list[dict]:
    path = exchange.file("protected_interfaces")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as problem:
        raise DccContractError(
            f"{path.name} is not valid JSON: {problem}") from None
    rows = document.get("interfaces") if isinstance(document, dict) else None
    if not isinstance(rows, list) or not rows:
        raise DccContractError(
            f"{path.name} declares no protected interface; a protected "
            f"interface file that protects nothing is worse than none, "
            f"because it reads as a check that passed")
    prepared = []
    for row in rows:
        name = str(row.get("name", "")).strip() if isinstance(
            row, dict) else ""
        indices = row.get("vertex_indices") if isinstance(row, dict) else None
        if not name:
            raise DccContractError(
                f"{path.name}: every protected interface needs a name")
        if not isinstance(indices, list) or not indices:
            raise DccContractError(
                f"{path.name}: protected interface {name!r} names no "
                f"vertices, so nothing about it could be checked")
        prepared.append({"name": name, "vertex_indices": [int(i)
                                                          for i in indices]})
    return prepared


def _check_protected_interfaces(exchange: ExchangeRecord, base_path: Path,
                                returned_path: Path, rule: dict,
                                units: str) -> list[dict]:
    """Every frozen vertex must still be where the base put it."""
    tolerance_mm = float(rule.get("protected_interface_tolerance_mm", 0.0))
    scale = MM_PER_UNIT.get(str(units), 1000.0)
    tolerance = tolerance_mm / scale

    base = _read_obj(base_path)["vertices"]
    returned = _read_obj(returned_path)["vertices"]
    evidence = []
    for interface in _protected_interfaces(exchange):
        worst = 0.0
        for index in interface["vertex_indices"]:
            if not 0 <= index < len(base) or index >= len(returned):
                raise DccContractError(
                    f"protected interface {interface['name']!r} names "
                    f"vertex {index}, which is out of range for the base "
                    f"({len(base)}) or the returned mesh "
                    f"({len(returned)})")
            moved = math.dist(base[index], returned[index])
            worst = max(worst, moved)
        if worst > tolerance:
            raise DccContractError(
                f"protected interface {interface['name']!r} moved "
                f"{worst * scale:.6f} mm and the exchange froze it "
                f"(tolerance {tolerance_mm:.6f} mm); a wrap that moved a "
                f"protected interface broke the joint it attaches to")
        evidence.append({"name": interface["name"],
                         "vertices": len(interface["vertex_indices"]),
                         "max_move_mm": worst * scale})
    return evidence


def _check_owned_objects(base_path: Path, returned_path: Path) -> list:
    """The return may not have grown an object the base never had."""
    expected = set(object_names(base_path))
    found = set(object_names(returned_path))
    undeclared = sorted(found - expected)
    if undeclared:
        raise DccContractError(
            f"the wrapped return carries undeclared owned object(s): "
            f"{undeclared}; the organic fit may not absorb "
            f"{list(EXCLUDED_FROM_ORGANIC_FIT)}, and an object the base "
            f"never had arrived from somewhere nothing declared")
    absent = sorted(expected - found)
    if absent:
        raise DccContractError(
            f"the wrapped return dropped owned object(s): {absent}; a "
            f"deleted object is a scope change and must be declared")
    return sorted(found)


def _check_preserved(exchange: ExchangeRecord, returned_path: Path,
                     rule: dict, units: str) -> dict:
    base_path = exchange.file("base_mesh")
    base = topology_identity(base_path)
    returned = topology_identity(returned_path)

    if base["vertex_count"] != returned["vertex_count"]:
        raise DccContractError(
            f"PRESERVED return changed the topology: the base has "
            f"{base['vertex_count']} vertices and the return has "
            f"{returned['vertex_count']}")
    if base["polygon_count"] != returned["polygon_count"]:
        raise DccContractError(
            f"PRESERVED return changed the topology: the base has "
            f"{base['polygon_count']} polygons and the return has "
            f"{returned['polygon_count']}")
    if base["topology_sha256"] != returned["topology_sha256"]:
        raise DccContractError(
            f"PRESERVED return changed the topology: the polygon indices "
            f"or the vertex order differ from the base "
            f"({base['topology_sha256'][:12]}... against "
            f"{returned['topology_sha256'][:12]}...); every weight, UV "
            f"and shape key bound by index would follow the wrong vertex")

    interfaces = _check_protected_interfaces(
        exchange, base_path, returned_path, rule, units)
    objects = _check_owned_objects(base_path, returned_path)
    return {
        "topology_sha256": returned["topology_sha256"],
        "vertex_count": returned["vertex_count"],
        "polygon_count": returned["polygon_count"],
        "matched_base": repo_relative(exchange.repo_root, base_path),
        "protected_interfaces": interfaces,
        "owned_objects": objects,
    }


def _check_declared_replacement(exchange: ExchangeRecord, by_role: dict,
                                repo_root: Path, returned_path: Path,
                                rule: dict) -> dict:
    status = rule.get("status", RATIFIED)
    if status != RATIFIED:
        raise DccContractError(
            f"this return declares topology mode DECLARED_REPLACEMENT, and "
            f"the rule that would check it is {status}: the "
            f"`declared_topology` convention was proposed in a worker lane "
            f"and never ratified by a ruling, so there is nothing here "
            f"with the authority to accept a replacement. Refusing is the "
            f"honest outcome -- checking a return against an unratified "
            f"rule would report a verdict nobody authorised. "
            f"{rule.get('why_not_ratified', '')}".strip())

    role = rule.get("required_return_role", DECLARED_TOPOLOGY_ROLE)
    if role not in by_role:
        raise DccContractError(
            f"a DECLARED_REPLACEMENT return must carry its new declared "
            f"topology identity in role {role!r}; a replacement nobody "
            f"described is exactly the undeclared topology change the "
            f"mode exists to refuse")

    path = repo_root / by_role[role]["path"]
    try:
        declared = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as problem:
        raise DccContractError(
            f"{path.name} is not valid JSON: {problem}") from None

    missing = [field for field in rule["must_declare"]
               if field not in declared]
    if missing:
        raise DccContractError(
            f"the declared topology identity is missing {sorted(missing)}; "
            f"a replacement must state what it replaced the base with")

    found = topology_identity(returned_path)
    for field in ("vertex_count", "polygon_count", "topology_sha256"):
        if declared[field] != found[field]:
            raise DccContractError(
                f"the declared topology identity contradicts the returned "
                f"mesh: it declares {field}={declared[field]!r} and the "
                f"bytes are {found[field]!r}; a declaration is a claim and "
                f"the file is the measurement")

    if sorted(str(name) for name in declared["object_names"]) \
            != sorted(found["object_names"]):
        raise DccContractError(
            f"the declared topology identity names objects "
            f"{sorted(declared['object_names'])} and the returned mesh "
            f"carries {sorted(found['object_names'])}; an undeclared "
            f"object is a scope change")

    expected = {row["name"] for row in _protected_interfaces(exchange)}
    kept = {str(name) for name in declared["protected_interfaces"]}
    dropped = sorted(expected - kept)
    if dropped:
        raise DccContractError(
            f"the declared replacement does not carry protected interface "
            f"{dropped}; replacing the topology does not release the "
            f"attachment interfaces the exchange froze")

    return {
        "topology_sha256": found["topology_sha256"],
        "vertex_count": found["vertex_count"],
        "polygon_count": found["polygon_count"],
        "declared_identity": repo_relative(repo_root, path),
        "protected_interfaces": sorted(kept),
        "owned_objects": sorted(found["object_names"]),
    }


def verify_wrap_return(repo_root, attempt_path) -> dict:
    """Re-read a sealed Wrap return and judge it, or refuse.

    Returns a verdict of `VERIFIED_FOR_ZBRUSH_HANDOFF` and, in the same
    breath, `VISUAL_REVIEW_REQUIRED`. The first is a statement about
    files and digests. The second is the fact that no machine has
    anything to say about whether the result LOOKS right -- Gary judges
    appearance, and approval of a wrapped head is not approval of the
    avatar.
    """
    root = Path(repo_root).resolve()
    attempt = read_attempt(root, attempt_path)
    if attempt.capability != CAPABILITY:
        raise DccContractError(
            f"attempt {attempt.attempt_id!r} was opened for capability "
            f"{attempt.capability!r}, not {CAPABILITY!r}")
    if not attempt.return_manifest_path.is_file():
        raise DccContractError(
            f"attempt {attempt.attempt_id!r} has no sealed return at "
            f"{attempt.return_manifest_path}; an unsealed attempt is work "
            f"in progress, not evidence")

    document = verify_return(root, attempt.return_manifest_path)
    if document["exchange_sha256"] != attempt.exchange_sha256:
        raise DccContractError(
            f"this return names exchange {document['exchange_sha256']} and "
            f"the attempt was opened against {attempt.exchange_sha256}")

    requirements = load_requirements()
    by_role = _require_return_roles(
        document, requirements["required_return_roles"])

    exchange_manifest = root / attempt.exchange_path
    verify_exchange(root, exchange_manifest)
    exchange = read_exchange_record(root, exchange_manifest)
    require_roles(exchange, REQUIRED_ROLES)

    mesh_role = requirements["mesh_roles"][0]
    returned_path = root / by_role[mesh_role]["path"]

    mode = document["topology_mode"]
    rule = _preservation_rule(mode)
    units = exchange.manifest["units"]
    if mode == TopologyMode.PRESERVED.value:
        topology = _check_preserved(exchange, returned_path, rule, units)
    else:
        topology = _check_declared_replacement(
            exchange, by_role, root, returned_path, rule)

    return {
        "schema": "af-dcc-wrap-verification/1",
        "verdict": VERDICT,
        "visual_approval": VISUAL_APPROVAL,
        "capability": CAPABILITY,
        "attempt_id": attempt.attempt_id,
        "attempt_path": repo_relative(root, attempt.path),
        "exchange_path": attempt.exchange_path,
        "exchange_sha256": attempt.exchange_sha256,
        "operator": document["operator"],
        "topology_mode": mode,
        "topology": topology,
        "wrapped_organic_mesh": by_role[mesh_role]["path"],
        "review_images": list(document["review_images"]),
        "excluded_from_organic_fit": list(EXCLUDED_FROM_ORGANIC_FIT),
        "not_granted": list(requirements["not_granted"]),
    }
