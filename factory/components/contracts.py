"""Load and totally validate the Lord Z component contracts.

Four document kinds live under `contracts/components/lord-z/`:

    foundation.json          af-avatar-component-foundation/1
    plans/<component>.json   af-avatar-component-plan/1
    packages/<...>.json      af-avatar-component-package/1
    assembly.json            af-avatar-assembly/1

THE FOUNDATION'S IDENTITY IS COMPUTED, NEVER STORED. `Foundation.sha256`
is the sha256 of the document's canonical JSON, computed by the loader;
the file carries no self-referential hash. Every plan pins that digest
and a plan pinned to another foundation refuses to load.

WHAT A NUMBER MAY NOT DO. A foundation value the measurement could not
establish is the literal string "UNMEASURED" and is listed under
`unmeasured`; `require_foundation` refuses a document whose `unmeasured`
list disagrees with its own contents in either direction, so nobody can
quietly replace an absence with a guess.

ASSEMBLY ELIGIBILITY IS SIX INDEPENDENT DISPOSITIONS, and the sixth is
Gary's. `assembly_eligibility` requires a PASS receipt for every
technical stage AND a visual resolution that is exactly
`VERIFIED_APPROVAL` with an event id; `APPROVED`, `REPORTED`, a chat
transcript or an empty string are not approvals.

NO bpy.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from factory.components import catalog
from factory.components.interfaces import (  # noqa: F401  (re-exported)
    interface_mismatches,
    interface_pairs,
    topological_order,
)
from factory.motion.contracts import ContractError, validate_against


class ComponentContractError(ContractError):
    """A component contract that cannot be trusted."""


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


@dataclass(frozen=True, slots=True)
class Foundation:
    avatar_id: str
    lineage_id: str
    sha256: str
    units: str
    coordinate_system: Mapping[str, object]
    interfaces: Mapping[str, Mapping[str, object]]
    protected_regions: Mapping[str, Mapping[str, object]]
    budgets: Mapping[str, int]
    components: tuple[str, ...]
    dependencies: Mapping[str, tuple[str, ...]]
    document: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class ComponentPlan:
    component_id: str
    foundation_sha256: str
    source_ids: tuple[str, ...]
    owned_surfaces: tuple[str, ...]
    protected_neighbors: tuple[str, ...]
    interface_ids: tuple[str, ...]
    required_stages: tuple[str, ...]
    kind: str
    bilateral: tuple[str, ...]
    depends_on: tuple[str, ...]
    construction: Mapping[str, object]
    visual_gate: str
    package_namespace: str
    pin_path: str
    foundation: Foundation | None
    document: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class Eligibility:
    eligible: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ItemVerification:
    separate_meshes: tuple[str, ...]
    unowned_visible_faces: int
    body_coverage_missing: int
    reasons: tuple[str, ...]


# --- reading -----------------------------------------------------------------

def _read(path: Path, what: str) -> dict:
    if not path.is_file():
        raise ComponentContractError(f"no {what} at {path}", path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ComponentContractError(f"cannot read {path}: {exc}", path) from exc
    except ValueError as exc:
        raise ComponentContractError(f"{path} is not JSON: {exc}", path) from exc
    if not isinstance(data, dict):
        raise ComponentContractError(f"{path} is not a JSON object", path)
    return data


def _schema(doc, schema_file: str, repo_root, what: str) -> list[str]:
    schema_root = Path(__file__).resolve().parents[2]
    try:
        validate_against(doc, schema_file, schema_root, path=what)
    except ContractError as exc:
        return list(exc.problems or [str(exc)])
    return []


def _walk_unmeasured(node, prefix="") -> list[str]:
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            out.extend(_walk_unmeasured(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out.extend(_walk_unmeasured(v, f"{prefix}[{i}]"))
    elif node == "UNMEASURED":
        out.append(prefix)
    return out


# --- require_* -----------------------------------------------------------------

def require_foundation(doc, *, repo_root) -> None:
    problems = _schema(doc, catalog.FOUNDATION_SCHEMA_FILE, repo_root,
                       "foundation.json")
    components = list(doc.get("components") or [])
    if components != list(catalog.COMPONENT_IDS):
        extra = sorted(set(components) - set(catalog.COMPONENT_IDS))
        missing = sorted(set(catalog.COMPONENT_IDS) - set(components))
        problems.append(
            f"components must be exactly the approved twelve in order; "
            f"extra {extra}, missing {missing}")
    deps = doc.get("dependencies") or {}
    for cid, row in deps.items():
        if cid not in catalog.COMPONENT_IDS:
            problems.append(f"dependencies names unknown component {cid!r}")
        for d in row:
            if d not in catalog.COMPONENT_IDS:
                problems.append(f"{cid} depends on unknown component {d!r}")
        if tuple(row) != catalog.DEPENDENCIES.get(cid, ()):
            problems.append(
                f"{cid} dependencies {list(row)} differ from the catalog's "
                f"{list(catalog.DEPENDENCIES.get(cid, ()))}")
    for cid in catalog.COMPONENT_IDS:
        if cid not in deps:
            problems.append(f"dependencies lacks {cid}")
    interfaces = doc.get("interfaces") or {}
    for iid, spec in catalog.INTERFACE_SPECS.items():
        row = interfaces.get(iid)
        if row is None:
            problems.append(f"interface {iid!r} is missing")
            continue
        between = list(row.get("between") or [])
        if len(between) != 2 or set(between) != set(spec.between):
            problems.append(
                f"interface {iid!r} must lie between {list(spec.between)}, "
                f"not {between}")
        if row.get("owner") != spec.owner:
            problems.append(
                f"interface {iid!r} owner must be {spec.owner!r}, not "
                f"{row.get('owner')!r}")
        if row.get("kind") != spec.kind:
            problems.append(f"interface {iid!r} kind must be {spec.kind!r}")
    for iid in interfaces:
        if iid not in catalog.INTERFACE_SPECS:
            problems.append(f"interface {iid!r} is not in the catalog")
    ownership = doc.get("surface_ownership") or {}
    for cid in catalog.COMPONENT_IDS:
        if cid not in ownership:
            problems.append(f"surface_ownership lacks {cid}")
    declared = sorted(doc.get("unmeasured") or [])
    found = sorted(p for p in _walk_unmeasured(
        {k: v for k, v in doc.items() if k != "unmeasured"})
                   if not p.startswith("interfaces."))
    if declared != found:
        problems.append(
            f"unmeasured must list exactly the UNMEASURED values outside "
            f"interfaces: declared {declared}, found {found}")
    for iid, row in interfaces.items():
        if row.get("kind") == "seam":
            for key in ("station", "plane_normal", "perimeter_m",
                        "local_frame"):
                if key not in row:
                    problems.append(f"seam {iid!r} lacks {key}")
    if problems:
        raise ComponentContractError(
            "foundation.json is not coherent: " + "; ".join(problems[:6]),
            "foundation.json", problems)


def require_component_plan(doc, *, foundation: Foundation, repo_root) -> None:
    problems = _schema(doc, catalog.PLAN_SCHEMA_FILE, repo_root,
                       "component plan")
    cid = doc.get("component_id")
    if cid not in catalog.COMPONENT_IDS:
        problems.append(f"component_id {cid!r} is not one of the twelve")
    if doc.get("foundation_sha256") != foundation.sha256:
        problems.append(
            f"plan {cid} pins foundation {doc.get('foundation_sha256')!r}; "
            f"the loaded foundation is {foundation.sha256}")
    for stage in doc.get("required_stages") or []:
        if stage not in catalog.STAGES:
            problems.append(f"plan {cid} requires unknown stage {stage!r}")
    if list(doc.get("required_stages") or []) != list(catalog.STAGES):
        problems.append(f"plan {cid} must require the twelve stages in order")
    for n in doc.get("protected_neighbors") or []:
        if n not in catalog.COMPONENT_IDS:
            problems.append(f"plan {cid} protects unknown component {n!r}")
    for iid in doc.get("interface_ids") or []:
        if iid not in foundation.interfaces:
            problems.append(f"plan {cid} claims unknown interface {iid!r}")
    for d in doc.get("depends_on") or []:
        if d not in catalog.COMPONENT_IDS:
            problems.append(f"plan {cid} depends on unknown component {d!r}")
    if cid in catalog.COMPONENT_IDS and \
            doc.get("kind") != catalog.COMPONENT_KIND[cid]:
        problems.append(f"plan {cid} kind must be {catalog.COMPONENT_KIND[cid]}")
    for sid in doc.get("source_ids") or []:
        if "attachment-hand4a" in sid:
            problems.append(
                f"plan {cid} names the old wrist collar {sid!r} as a source")
    if problems:
        raise ComponentContractError(
            f"plan {cid} is not coherent: " + "; ".join(problems[:6]),
            f"plans/{cid}.json", problems)


def require_package(doc, *, repo_root) -> None:
    problems = _schema(doc, catalog.PACKAGE_SCHEMA_FILE, repo_root,
                       "component package")
    if doc.get("component_id") not in catalog.COMPONENT_IDS:
        problems.append(f"package component_id {doc.get('component_id')!r} "
                        f"is not one of the twelve")
    if not doc.get("members"):
        problems.append("package lists no members")
    if problems:
        raise ComponentContractError(
            "component package is not coherent: " + "; ".join(problems[:6]),
            None, problems)


MAX_SKINNED_MESHES = 2          # PC-Good rank limit for skinned meshes in the delivery (allocation: body + one garment mesh)


# The complete intended sets, fixed in code so a contract edit cannot shrink them (Codex delivery review, finding 3).
DELIVERY_ACCEPTANCE_IDS = ("default_appearance", "materials", "independent_toggles", "deformation_poses",
                           "weights_audit_full", "assembly_budget", "unity_parity", "runtime_controls")
DELIVERY_REQUIRED_TOGGLES = ("trousers", "sash", "banner", "rear_panel", "side_flap", "collar", "armbands",
                             "cuffs", "ear_hoops", "forehead_bezel", "trim")
DELIVERY_PARKED_TOGGLES = ("vest",)


def delivery_problems(doc) -> list:
    """Check the optional `delivery` block: an explicit source-to-delivery mapping.

    `separate_meshes` stays the list of SOURCE components; the delivery objects are `delivery.meshes`.
    """
    d = doc.get("delivery")
    if d is None:
        return []
    out = []
    meshes = list(d.get("meshes") or [])
    ids = [m.get("id") for m in meshes]
    if len(set(ids)) != len(ids):
        out.append("delivery mesh ids are not unique")
    owner = {}
    for m in meshes:
        for s in m.get("sources") or ():
            if s in owner:
                out.append(f"delivery source {s} is mapped to both {owner[s]} and {m.get('id')}")
            owner[s] = m.get("id")
    anatomical = [c for c in catalog.COMPONENT_IDS if catalog.COMPONENT_KIND[c] == "anatomy"]
    for c in catalog.COMPONENT_IDS:
        if c not in owner:
            out.append(f"source {c} is not mapped to any delivery mesh")
    kind_of = {m.get("id"): m.get("kind") for m in meshes}
    for c in anatomical:
        if c in owner and kind_of.get(owner[c]) != "body":
            out.append(f"anatomical source {c} must be delivered in the body mesh")
    for c in doc.get("separate_meshes") or ():
        if c in owner and kind_of.get(owner[c]) != "garment":
            out.append(f"separate source {c} must be delivered in a garment mesh")
    if sum(1 for m in meshes if m.get("skinned")) > MAX_SKINNED_MESHES:
        out.append(f"more than {MAX_SKINNED_MESHES} skinned delivery meshes")
    for m in meshes:
        if m.get("weld_between_sources") is not False:
            out.append(f"{m.get('id')}: distinct sources must not be welded")
    toggles = list(d.get("toggles") or [])
    keys = [t.get("key") for t in toggles]
    tids = [t.get("id") for t in toggles]
    if len(set(keys)) != len(keys) or len(set(tids)) != len(tids):
        out.append("toggle ids/keys are not unique")
    for t in toggles:
        if t.get("source") not in owner:
            out.append(f"toggle {t.get('id')}: source {t.get('source')} is not in any delivery mesh")
        elif kind_of.get(owner[t["source"]]) != "garment":
            out.append(f"toggle {t.get('id')}: source is not on a garment mesh")
        if t.get("required") and t.get("status") != "REQUIRED":
            out.append(f"toggle {t.get('id')}: required toggle must have status REQUIRED")
    ac = [a.get("id") for a in d.get("acceptance") or ()]
    if len(set(ac)) != len(ac):
        out.append("delivery acceptance ids are not unique")
    for need in DELIVERY_ACCEPTANCE_IDS:
        if need not in ac:
            out.append(f"delivery acceptance lacks {need}")
    for extra in sorted(set(ac) - set(DELIVERY_ACCEPTANCE_IDS)):
        out.append(f"delivery acceptance has an unknown entry {extra}")
    for a in d.get("acceptance") or ():
        if a.get("status") != "REQUIRED_UNPROVEN":
            out.append(f"delivery acceptance {a.get('id')}: the contract holds requirements, not verdicts")
    by_id = {t.get("id"): t for t in toggles}
    for need in DELIVERY_REQUIRED_TOGGLES:
        t = by_id.get(need)
        if t is None:
            out.append(f"required toggle {need} is missing")
        elif t.get("required") is not True or t.get("status") != "REQUIRED":
            out.append(f"toggle {need} must stay required")
    for need in DELIVERY_PARKED_TOGGLES:
        if need not in by_id:
            out.append(f"parked toggle {need} is missing")
    return out


def require_assembly(doc, *, foundation: Foundation, repo_root) -> None:
    problems = _schema(doc, catalog.ASSEMBLY_SCHEMA_FILE, repo_root,
                       "assembly.json")
    problems += delivery_problems(doc)
    if doc.get("foundation_sha256") != foundation.sha256:
        problems.append("assembly pins a different foundation")
    if list(doc.get("inputs") or []) != list(catalog.COMPONENT_IDS):
        problems.append("assembly inputs must be exactly the twelve in order")
    for key, value in (doc.get("may_not") or {}).items():
        if value is not False:
            problems.append(f"may_not.{key} must be false")
    for key in ("global_remesh", "decimate", "move_protected_vertices",
                "change_source_identity", "reuse_old_body_collars",
                "hide_failed_seam_behind_cuff",
                "treat_technical_pass_as_visual_approval"):
        if key not in (doc.get("may_not") or {}):
            problems.append(f"may_not lacks {key}")
    for key, value in (doc.get("may") or {}).items():
        if key in (doc.get("may_not") or {}):
            problems.append(f"{key} is both permitted and forbidden")
    if problems:
        raise ComponentContractError(
            "assembly.json is not coherent: " + "; ".join(problems[:6]),
            "assembly.json", problems)


# --- loaders -----------------------------------------------------------------------

def _base(repo_root) -> Path:
    return Path(repo_root) / Path(*catalog.CONTRACTS_DIR.split("/"))


def load_foundation(repo_root) -> Foundation:
    path = _base(repo_root) / "foundation.json"
    doc = _read(path, "foundation")
    require_foundation(doc, repo_root=repo_root)
    frozen = _freeze(doc)
    return Foundation(
        avatar_id=doc["avatar_id"], lineage_id=doc["lineage_id"],
        sha256=catalog.foundation_digest_of(doc), units=doc["units"],
        coordinate_system=frozen["coordinate_system"],
        interfaces=frozen["interfaces"],
        protected_regions=frozen["protected_regions"],
        budgets=frozen["budgets"],
        components=tuple(doc["components"]),
        dependencies=frozen["dependencies"],
        document=frozen)


def load_component_plan(component_id: str, repo_root,
                        foundation: Foundation | None = None) -> ComponentPlan:
    if component_id not in catalog.COMPONENT_IDS:
        raise ComponentContractError(
            f"{component_id!r} is not one of the twelve components")
    foundation = foundation or load_foundation(repo_root)
    path = _base(repo_root) / "plans" / f"{component_id}.json"
    doc = _read(path, f"component plan for {component_id}")
    if doc.get("component_id") != component_id:
        raise ComponentContractError(
            f"{path} is the plan for {doc.get('component_id')!r}, not "
            f"{component_id!r}", path)
    require_component_plan(doc, foundation=foundation, repo_root=repo_root)
    frozen = _freeze(doc)
    return ComponentPlan(
        component_id=component_id,
        foundation_sha256=doc["foundation_sha256"],
        source_ids=tuple(doc["source_ids"]),
        owned_surfaces=tuple(doc["owned_surfaces"]),
        protected_neighbors=tuple(doc["protected_neighbors"]),
        interface_ids=tuple(doc["interface_ids"]),
        required_stages=tuple(doc["required_stages"]),
        kind=doc["kind"],
        bilateral=tuple(doc.get("bilateral") or ()),
        depends_on=tuple(doc.get("depends_on") or ()),
        construction=frozen.get("construction", MappingProxyType({})),
        visual_gate=doc["visual_gate"],
        package_namespace=doc["package_namespace"],
        pin_path=doc["pin_path"],
        foundation=foundation,
        document=frozen)


def load_component_plans(repo_root, foundation: Foundation | None = None
                         ) -> Mapping[str, ComponentPlan]:
    foundation = foundation or load_foundation(repo_root)
    plans = {cid: load_component_plan(cid, repo_root, foundation)
             for cid in catalog.COMPONENT_IDS}
    return MappingProxyType(plans)


def load_assembly(repo_root, foundation: Foundation | None = None) -> Mapping:
    foundation = foundation or load_foundation(repo_root)
    doc = _read(_base(repo_root) / "assembly.json", "assembly plan")
    require_assembly(doc, foundation=foundation, repo_root=repo_root)
    return _freeze(doc)


# --- eligibility --------------------------------------------------------------------

def complete_technical_receipts(plan: ComponentPlan) -> Mapping[str, Mapping]:
    """A synthetic complete receipt set, for tests and dry runs: one PASS
    per technical stage. It carries no candidate identity on purpose."""
    return MappingProxyType({
        stage: MappingProxyType({"stage": stage, "status": "PASS"})
        for stage in catalog.TECHNICAL_STAGES})


def evidenced_receipts_for_tests(plan: ComponentPlan, staging) -> Mapping[str, Mapping]:
    """Synthetic rows WITH sealed evidence files, for tests that need an
    eligible receipt set. The evidence says `af-test-evidence/1` so nothing
    downstream can mistake it for a measurement."""
    from factory.fidelity import sealed
    staging = Path(staging)
    rows = {}
    for stage in catalog.TECHNICAL_STAGES:
        doc = sealed.seal({"schema": "af-test-evidence/1", "stage": stage, "verdict": "PASS"})
        rel = f"evidence-{stage}.json"
        (staging / rel).write_text(json.dumps(doc), encoding="utf-8", newline="\n")
        rows[stage] = MappingProxyType({"stage": stage, "status": "PASS",
                                        "instrument": "test.evidence", "evidence_path": rel,
                                        "evidence_sha256": doc["digest"]})
    return MappingProxyType(rows)


def _is_hex64(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def assembly_eligibility(plan: ComponentPlan, receipts, visual_resolution
                         ) -> Eligibility:
    reasons: list[str] = []
    receipts = dict(receipts or {})
    # Reasons are CODES a caller can match exactly, not prose.
    for stage in catalog.TECHNICAL_STAGES:
        row = receipts.get(stage)
        if row is None:
            reasons.append(f"RECEIPT_MISSING:{stage}")
            continue
        if str(row.get("status", "")).upper() != "PASS":
            reasons.append(f"RECEIPT_NOT_PASS:{stage}:{row.get('status')}")
        if not _is_hex64(row.get("evidence_sha256")) or not row.get("instrument"):
            # a PASS string with nothing behind it is the false green this
            # design exists to close (spec 9); the runner validated the bytes
            reasons.append(f"RECEIPT_ROW_WITHOUT_EVIDENCE:{stage}")
    resolution = (visual_resolution or {}).get("resolution")
    if resolution != "VERIFIED_APPROVAL":
        # the missing disposition, named: assembly requires exactly
        # VERIFIED_APPROVAL from the independent resolver
        reasons.append("VERIFIED_APPROVAL")
    elif not (visual_resolution or {}).get("event_id"):
        reasons.append("VERIFIED_APPROVAL_WITHOUT_EVENT_ID")
    return Eligibility(not reasons, tuple(reasons))


def verify_item(candidate_inventory, plan: ComponentPlan) -> ItemVerification:
    """Is this garment/item a REAL separate mesh over a real body?"""
    reasons: list[str] = []
    meshes = list((candidate_inventory or {}).get("meshes") or [])
    owned = tuple(m["name"] for m in meshes
                  if m.get("owner_component") == plan.component_id
                  and m.get("separate", False))
    unowned = sum(int(m.get("visible_faces", 0)) for m in meshes
                  if not m.get("owner_component"))
    coverage = list(plan.construction.get("body_coverage", ()))
    present = set((candidate_inventory or {}).get("body_surfaces_present")
                  or [])
    missing = [r for r in coverage if r not in present]
    if plan.kind != "anatomy" and not owned:
        reasons.append(
            f"{plan.component_id} has no separate mesh of its own; a "
            f"material-coloured region on another mesh is not an item")
    if unowned:
        reasons.append(f"{unowned} visible faces belong to no component")
    if missing:
        reasons.append(
            f"the body beneath {plan.component_id} is absent for {missing}")
    return ItemVerification(owned, unowned, len(missing), tuple(reasons))
