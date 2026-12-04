"""The ZBrush human-authoring checkpoint.

WHERE A HUMAN FIXES ONE SPECIFIC VISIBLE DEFECT. Wrap moves a reusable
base onto an approved target; ZBrush is where a person repairs what the
transfer could not, and hands back both a game-resolution mesh and the
high sculpt it came from.

THREE THINGS THIS REFUSES, and each is a way the sentence above rots:

  * A SCULPT WITH NO NAMED DEFECT. "Improve it" is not a brief. The
    working unit in this repository is `exact candidate -> readable
    renders -> a SPECIFIC visible defect -> a scoped correction -> a
    MATCHED rerender`, and a packet that cannot name the defect cannot
    produce the fourth step or judge the fifth. So the brief must name
    a surface that EXISTS in this operation -- an object in the base
    mesh or a declared protected interface -- and the refusal lists the
    names it would have accepted.

  * A SILENT TOPOLOGY CHANGE. ZBrush will hand back a mesh whose vertex
    order no longer matches and say nothing, which invalidates every UV,
    weight and shape key bound by index. PRESERVED is measured against
    THE WRAP OUTPUT, not the original pre-wrap base: ZBrush receives the
    wrapped mesh, and comparing against the wrong parent would pass a
    real corruption.

  * IMAGES READ AS APPROVAL. The return carries four captures. Four
    captures prove four files exist. `technical_verdict` and
    `visual_verdict` are returned in the same breath for that reason.

WHAT THIS DOES NOT DECIDE. Where a `DECLARED_REPLACEMENT` states its new
topology is an OPEN RULING. The `declared_topology` convention was
proposed inside the `dcc-t5-wrap` lane and answered by the Lead in a
commit message, which is not a ratification mechanism; that elevation is
retracted. This adapter therefore refuses a replacement exactly as the
Wrap adapter does, so the two cannot drift apart while the question is
unanswered. T6 does not pick a convention on its own.

ZBrush is NOT installed and nothing here installs, probes, launches or
spends. No `bpy`, no `.blend`, no Blender: the canonical importer is the
Blender-side module and it runs under the capacity-one writer lease.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from factory.dcc.attempts import create_attempt, read_attempt, verify_return
from factory.dcc.exchange import (ExchangeRecord, read_exchange_record,
                                  repo_relative, sha256_file, verify_exchange,
                                  write_json_exclusive)
from factory.dcc.model import DccContractError
from factory.dcc.schema import REPO_ROOT
# `_check_protected_interfaces` is imported by its private name on
# purpose. The alternative is a SECOND copy of the rule in this
# module, and a second private copy of a rule is exactly what this
# repository has watched drift before -- four cuff rebuilds appended
# beside the original because nothing shared one definition. One
# implementation, both adapters, and a change to it moves both.
from factory.dcc.wrap import (_check_protected_interfaces,
                              object_names, topology_identity)

#: The capability key in `config/dcc-tools.toml` and the technology id
#: in `assets/TECHNOLOGY.json`. One name, so a packet cannot be prepared
#: from an exchange addressed to a different application.
CAPABILITY = "zbrush"

#: The two verdicts, returned together and never separately.
TECHNICAL_VERDICT = "VERIFIED_FOR_INGEST"
VISUAL_VERDICT = "VISUAL_REVIEW_REQUIRED"
APPROVES = "NOTHING"

#: A contract rule runs only when somebody ratified it.
RATIFIED = "RATIFIED"

PACKET_NAME = "operator-packet.json"
PACKET_SCHEMA = "af-dcc-zbrush-packet/1"
EXPORT_PATH = "return/game-mesh.obj"
DECLARED_TOPOLOGY_ROLE = "declared_topology"

REQUIREMENTS_PATH = (REPO_ROOT / "contracts" / "dcc"
                     / "zbrush-return-requirements.json")

#: Spelled out here AND in the contract, so the pair drifting apart is
#: a test failure rather than a silent disagreement.
REQUIRED_EXCHANGE_ROLES = frozenset({
    "base_mesh", "high_resolution_target", "protected_interfaces",
    "cameras", "target_board",
})

ZBRUSH_RETURN_ROLES = frozenset({
    "zbrush_project", "game_mesh", "high_sculpt", "front_capture",
    "rear_capture", "side_capture", "three_quarter_capture",
    "authoring_note",
})


@dataclass(frozen=True)
class OperatorPacket:
    """What a human is asked to open, fix, and hand back."""

    attempt: object
    path: Path
    instructions: dict


# -------------------------------------------------------- the contract


@lru_cache(maxsize=1)
def load_requirements() -> dict:
    """The ZBrush acceptance rules, as committed data."""
    if not REQUIREMENTS_PATH.is_file():
        raise DccContractError(
            f"the ZBrush return requirements are missing: "
            f"{REQUIREMENTS_PATH}; the rules are data and the adapter does "
            f"not carry a private copy of them")
    return json.loads(REQUIREMENTS_PATH.read_text(encoding="utf-8"))


def _preservation_rule(mode: str) -> dict:
    rules = load_requirements()["preservation_rules"]
    if mode not in rules:
        raise DccContractError(
            f"topology mode {mode!r} has no rule in "
            f"{REQUIREMENTS_PATH.name}")
    return rules[mode]


# ----------------------------------------------------------- the brief


def _surfaces(exchange: ExchangeRecord) -> list:
    """Every name a defect brief may legitimately point at."""
    names = list(object_names(exchange.file("base_mesh")))
    document = json.loads(
        exchange.file("protected_interfaces").read_text(encoding="utf-8"))
    names.extend(str(row["name"]) for row in document.get("interfaces", []))
    return sorted(set(names))


def check_defect_brief(brief, exchange: ExchangeRecord) -> str:
    """Refuse a brief that names nothing in this operation.

    Not a length rule. A length rule measures typing; this measures
    whether the sentence points at a surface that actually exists here,
    which is the property that makes a correction scoped and a rerender
    matchable.
    """
    text = "" if brief is None else str(brief)
    if not text.strip():
        raise DccContractError(
            "a ZBrush attempt needs a specific visible defect to correct; "
            "an empty brief cannot produce a scoped correction and cannot "
            "be judged against a matched rerender afterwards")

    available = _surfaces(exchange)
    lowered = text.lower()
    if not any(name.lower() in lowered for name in available):
        raise DccContractError(
            f"this defect brief names no surface in this operation, so it "
            f"is not a brief about this operation: {text!r}. Name one of "
            f"{available} -- an object in the base mesh or a declared "
            f"protected interface. 'Improve it' cannot produce a scoped "
            f"correction or be judged after a rerender")
    return text


# ---------------------------------------------------------- the packet


def require_roles(exchange: ExchangeRecord, roles) -> None:
    missing = sorted(role for role in roles
                     if role not in {a.role for a in exchange.artifacts})
    if missing:
        raise DccContractError(
            f"this exchange cannot drive a ZBrush attempt; it is missing "
            f"{missing}. Every one of {sorted(roles)} is required, and a "
            f"packet assembled without one sends a human to sculpt "
            f"against something nobody supplied")


def prepare_zbrush_attempt(repo_root, exchange_path, attempt_id, *,
                           defect_brief, operator=None) -> OperatorPacket:
    """Write the operator packet. Nothing is launched.

    Everything is refused BEFORE the attempt is opened, so a typo in a
    brief does not burn an attempt id -- a retry is a new id, and ids
    are not free.
    """
    root = Path(repo_root).resolve()
    manifest_path = Path(exchange_path).resolve()
    if not manifest_path.is_absolute():
        manifest_path = (root / exchange_path).resolve()

    verify_exchange(root, manifest_path)
    exchange = read_exchange_record(root, manifest_path)

    declared = exchange.manifest.get("tool_capability")
    if declared != CAPABILITY:
        raise DccContractError(
            f"this exchange is addressed to {declared!r} and this adapter "
            f"prepares {CAPABILITY!r} attempts; a packet built from "
            f"somebody else's operation is a mis-delivery, not a retry")

    require_roles(exchange, REQUIRED_EXCHANGE_ROLES)
    brief = check_defect_brief(defect_brief, exchange)

    # only now, after every refusal, does an id get spent
    attempt = create_attempt(root, manifest_path, CAPABILITY, attempt_id)

    requirements = load_requirements()
    instructions = {
        "schema": PACKET_SCHEMA,
        "capability": CAPABILITY,
        "attempt_id": attempt.attempt_id,
        "operator": operator,
        "visible_defect": brief,
        "open_this": repo_relative(root, exchange.file("base_mesh")),
        "base_mesh_is": requirements["base_mesh_is"],
        "sculpt_against": repo_relative(
            root, exchange.file("high_resolution_target")),
        "protected_interfaces": repo_relative(
            root, exchange.file("protected_interfaces")),
        "cameras": repo_relative(root, exchange.file("cameras")),
        "target_board": repo_relative(root, exchange.file("target_board")),
        "export_to": EXPORT_PATH,
        "required_return_roles": sorted(ZBRUSH_RETURN_ROLES),
        "topology_modes": sorted(requirements["preservation_rules"]),
        "must_preserve": requirements[
            "preservation_rules"]["PRESERVED"]["must_match_base"],
        "declared_replacement_status": requirements[
            "preservation_rules"]["DECLARED_REPLACEMENT"]["status"],
        "invocation": requirements["invocation"],
        "not_granted": requirements["not_granted"],
        "not_granted_why": requirements["not_granted_why"],
    }
    path = write_json_exclusive(attempt.path / PACKET_NAME, instructions)
    return OperatorPacket(attempt=attempt, path=path,
                          instructions=instructions)


# ---------------------------------------------------------- the return


def _require_return_roles(document: dict, roles) -> dict:
    by_role = {row["role"]: row for row in document["artifacts"]}
    missing = sorted(role for role in roles if role not in by_role)
    if missing:
        raise DccContractError(
            f"this ZBrush return is missing {missing}; every one of "
            f"{sorted(roles)} is required, and a sculpt handed back "
            f"without its project file or its captures cannot be "
            f"re-opened or reviewed")
    return by_role


def _check_preserved(exchange: ExchangeRecord, returned_path: Path,
                     rule: dict) -> dict:
    base_path = exchange.file("base_mesh")
    base = topology_identity(base_path)
    found = topology_identity(returned_path)

    for field in ("vertex_count", "polygon_count", "topology_sha256"):
        if base[field] != found[field]:
            raise DccContractError(
                f"topology changed under PRESERVED: the Wrap output has "
                f"{field}={base[field]!r} and the returned mesh has "
                f"{found[field]!r}. Moving vertices is the job; changing "
                f"the vertex count, the polygon index stream or the vertex "
                f"order silently invalidates every UV, weight and shape "
                f"key bound to it by index")

    interfaces = _check_protected_interfaces(
        exchange, base_path, returned_path, rule,
        exchange.manifest.get("units", "METERS"))
    return {
        "topology_sha256": found["topology_sha256"],
        "vertex_count": found["vertex_count"],
        "polygon_count": found["polygon_count"],
        "matched_wrap_output": repo_relative(exchange.repo_root, base_path),
        "protected_interfaces": interfaces,
    }


def _check_declared_replacement(rule: dict) -> dict:
    """Refuse while the convention is unratified. T6 decides nothing."""
    status = rule.get("status", RATIFIED)
    if status != RATIFIED:
        raise DccContractError(
            f"this return declares topology mode DECLARED_REPLACEMENT, and "
            f"the rule that would check it is {status}: WHERE a "
            f"replacement declares its new topology is an open ruling, so "
            f"this adapter refuses exactly as the Wrap adapter does rather "
            f"than picking a convention of its own and letting the two "
            f"drift apart. {rule.get('why_not_ratified', '')}".strip())
    raise DccContractError(
        "a ratified DECLARED_REPLACEMENT path is not implemented; the "
        "ruling that ratifies it decides what it must check")


def verify_zbrush_return(repo_root, attempt_path) -> dict:
    """Re-read a sealed ZBrush return and judge it, or refuse.

    Returns `VERIFIED_FOR_INGEST` and `VISUAL_REVIEW_REQUIRED` in the
    same breath. The first is a statement about files, digests and
    vertex indices. The second is the fact that no machine has anything
    to say about whether the sculpt LOOKS right.
    """
    root = Path(repo_root).resolve()
    attempt = read_attempt(root, attempt_path)
    if attempt.capability != CAPABILITY:
        raise DccContractError(
            f"attempt {attempt.attempt_id!r} was opened for capability "
            f"{attempt.capability!r}, not {CAPABILITY!r}; a Wrap attempt is "
            f"not a ZBrush attempt whatever it happens to contain")
    if not attempt.return_manifest_path.is_file():
        raise DccContractError(
            f"attempt {attempt.attempt_id!r} has no sealed return at "
            f"{attempt.return_manifest_path}; an unsealed attempt is work "
            f"in progress, not evidence")

    document = verify_return(root, attempt.return_manifest_path)
    by_role = _require_return_roles(document, ZBRUSH_RETURN_ROLES)

    exchange = read_exchange_record(root, root / attempt.exchange_path)
    verify_exchange(root, root / attempt.exchange_path)

    mode = document["topology_mode"]
    rule = _preservation_rule(mode)
    returned_path = root / by_role["game_mesh"]["path"]

    if mode == "PRESERVED":
        topology = _check_preserved(exchange, returned_path, rule)
    else:
        topology = _check_declared_replacement(rule)

    requirements = load_requirements()
    return {
        "technical_verdict": TECHNICAL_VERDICT,
        "visual_verdict": VISUAL_VERDICT,
        "approves": APPROVES,
        "attempt_id": attempt.attempt_id,
        "topology_mode": mode,
        "topology": topology,
        "return_sha256": sha256_file(attempt.return_manifest_path),
        "review_images": list(document["review_images"]),
        "not_granted": list(requirements["not_granted"]),
        "not_granted_why": requirements["not_granted_why"],
        "what_the_images_prove": (
            "that the files exist and hash to what the return claims. "
            "Nothing about whether the sculpt looks right, and nothing "
            "about whether Gary has seen it"),
    }
