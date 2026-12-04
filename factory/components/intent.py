"""Bind item INTENT before a surface is touched, then select a supported route or REFUSE.

Gameplan milestone 1 (docs/research/2026-10-24-CLOTHING-JEWELRY-AUTOMATION-GAMEPLAN.md, adopted with
amendments R1-R6 by docs/handoffs/2026-10-24-order-research-adoption.md).

Three files, no new configuration system:

    schema/af-component-intent-1.schema.json                 the record an item carries
    contracts/recipes/capabilities/garment-capabilities.json routes, their states and landmarks, BESIDE the
                                                             garment recipe (R4: one state machine)
    contracts/components/lord-z/intent/frozen-rulings.json   the standing rulings a record may not reopen (R2)

A component plan binds records through its OPTIONAL `intent_records`; a plan without it loads exactly as before.

WHAT THIS MODULE REFUSES, AND WHY IT NEVER FALLS THROUGH.  `select_route` returns a `RouteSelection` (route, why it
suits, what it cannot solve) or a typed `RouteRefusal`.  It never substitutes the trousers fitter: an item kind with
no route, a region mixing incompatible behaviors, an unknown anchor, a record bound to another product or body,
inconsistent units, contradictory layer relations, an absent intent, a gate basis that cites an unrun research track
(R3), a VERIFIED_FOR_PROFILE claim the table cannot back, and any disagreement with a frozen ruling are all refusals.

STATE IS DERIVED, NEVER READ FROM THE RECORD.  A record's `claimed_state` is a claim; the route's state is the
capability table's.  Nothing is VERIFIED_FOR_PROFILE until a qualification record exists (learning-loop ritual, later
milestone).

NO bpy, no geometry, no writer is called.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from factory.motion.contracts import ContractError, validate_against

INTENT_SCHEMA_FILE = "af-component-intent-1.schema.json"
CAPABILITIES_PATH = Path("contracts") / "recipes" / "capabilities" / "garment-capabilities.json"
INTENT_DIR = Path("contracts") / "components" / "lord-z" / "intent"
FROZEN_PATH = INTENT_DIR / "frozen-rulings.json"
ALLOCATION_PATH = Path("contracts") / "budget" / "lord-z-allocation.json"

# refusal codes (stable strings; tests and receipts bind to them)
INTENT_ABSENT = "INTENT_ABSENT"
NOT_APPLICABLE = "NOT_APPLICABLE"
SCHEMA = "SCHEMA"
WRONG_PRODUCT = "WRONG_PRODUCT"
WRONG_BODY = "WRONG_BODY"
UNIT_INCONSISTENT = "UNIT_INCONSISTENT"
UNKNOWN_ANCHOR = "UNKNOWN_ANCHOR"
INCOMPATIBLE_BEHAVIORS = "INCOMPATIBLE_BEHAVIORS"
CONTRADICTORY_LAYERS = "CONTRADICTORY_LAYERS"
UNIVERSAL_CONSTANT = "UNIVERSAL_CONSTANT"
UNRUN_TRACK_BASIS = "UNRUN_TRACK_BASIS"
UNKNOWN_ROUTE = "UNKNOWN_ROUTE"
NO_ROUTE_FOR_KIND = "NO_ROUTE_FOR_KIND"
UNSUPPORTED_REGION_BEHAVIOR = "UNSUPPORTED_REGION_BEHAVIOR"
CLAIM_NOT_QUALIFIED = "CLAIM_NOT_QUALIFIED"
REQUIRED_FIELD_MISSING = "REQUIRED_FIELD_MISSING"
BUDGET_MISMATCH = "BUDGET_MISMATCH"
FROZEN_RULING = "FROZEN_RULING"
CAPABILITY_TABLE = "CAPABILITY_TABLE"


@dataclass(frozen=True, slots=True)
class RouteRefusal:
    code: str
    reason: str
    also: tuple = ()          # every other refusal found, as (code, reason) pairs

    @property
    def refused(self) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class RouteSelection:
    route_id: str
    state: str                          # the TABLE's state, never the record's claim
    item_id: str
    why_suits: str
    cannot_solve: tuple
    regions: Mapping[str, tuple]        # region id -> behavior classes
    unknown_values: tuple               # paths of quantities that are still UNKNOWN
    unknowns: tuple                     # the record's declared unknowns
    explanation: str

    @property
    def refused(self) -> bool:
        return False


# --- loading ---------------------------------------------------------------------------------------------------

def _read_json(path: Path, what: str) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ContractError(f"cannot read {what} at {path}: {exc}", path) from exc
    if not isinstance(data, dict):
        raise ContractError(f"{what} at {path} is not a JSON object", path)
    return data


def load_capabilities(repo_root) -> dict:
    table = _read_json(Path(repo_root) / CAPABILITIES_PATH, "garment capability table")
    problems = capability_problems(table, repo_root)
    if problems:
        raise ContractError("garment capability table is not coherent: " + "; ".join(problems[:6]),
                            str(CAPABILITIES_PATH), problems)
    return table


def load_intent(path, repo_root=None) -> dict:
    p = Path(path)
    if not p.is_absolute() and repo_root is not None:
        p = Path(repo_root) / p
    return _read_json(p, "intent record")


def load_frozen_rulings(repo_root) -> dict:
    return _read_json(Path(repo_root) / FROZEN_PATH, "frozen rulings")


def load_allocation(repo_root) -> dict | None:
    p = Path(repo_root) / ALLOCATION_PATH
    return _read_json(p, "allocation") if p.is_file() else None


def plan_intent_records(plan, repo_root) -> list:
    """Load the records a plan binds through `intent_records` (empty for every legacy plan)."""
    doc = getattr(plan, "document", plan)
    return [load_intent(rel, repo_root) for rel in (doc.get("intent_records") or ())]


# --- the capability table (R4) -----------------------------------------------------------------------------------

def _predicate_names() -> set:
    return set(PREDICATES)


def capability_problems(table, repo_root=None) -> list:
    """The table must be coherent, and a VERIFIED_FOR_PROFILE state must be backed by a qualification record."""
    out = []
    states = list(table.get("states") or [])
    if states != ["EXPERIMENTAL", "VERIFIED_FOR_PROFILE"]:
        out.append(f"states must be [EXPERIMENTAL, VERIFIED_FOR_PROFILE], not {states}")
    need = list(table.get("promotion_requires") or [])
    seen = set()
    for r in table.get("routes") or []:
        rid = r.get("id")
        if rid in seen:
            out.append(f"route {rid!r} is listed twice")
        seen.add(rid)
        if r.get("state") not in states:
            out.append(f"route {rid!r} has unknown state {r.get('state')!r}")
        if r.get("requires_intent") is not True:
            out.append(f"route {rid!r} must require intent (no generic fitting default for a qualified route)")
        for pred in r.get("requires") or []:
            if pred not in _predicate_names():
                out.append(f"route {rid!r} requires unknown predicate {pred!r}")
        for key in ("why_suits", "cannot_solve", "item_kinds", "region_behavior_classes"):
            if not r.get(key):
                out.append(f"route {rid!r} lacks {key}")
        if r.get("state") == "VERIFIED_FOR_PROFILE":
            q = r.get("qualification")
            if not isinstance(q, dict):
                out.append(f"route {rid!r} claims VERIFIED_FOR_PROFILE with no qualification record")
                continue
            for k in need:
                if not q.get(k):
                    out.append(f"route {rid!r} qualification lacks {k}")
            st = q.get("synthetic_test")
            if st and repo_root is not None and not (Path(repo_root) / str(st).split("::")[0]).is_file():
                out.append(f"route {rid!r} qualification names a synthetic test that does not exist: {st}")
        elif r.get("qualification") not in (None, {}):
            out.append(f"route {rid!r} carries a qualification but is not VERIFIED_FOR_PROFILE")
    for pair in table.get("incompatible_behaviors_within_one_region") or []:
        if len(pair) != 2:
            out.append(f"incompatible pair {pair} is not a pair")
    out.extend(_forbidden_track_problems(table.get("routes"), table, "capability table"))
    return out


# --- walking helpers ---------------------------------------------------------------------------------------------

_LENGTH = {"m": 1.0, "mm": 0.001}
_DIMENSION = {"m": "length", "mm": "length", "leg_units": "relative", "fraction": "relative",
              "deg": "angle", "count": "count", "tris": "count"}


def _walk(node, path=""):
    yield path, node
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _walk(v, f"{path}.{k}" if path else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, f"{path}[{i}]")


def _quantities(doc):
    for path, node in _walk(doc):
        if isinstance(node, dict) and {"value", "unit", "binding"} <= set(node):
            yield path, node


def _as_m(q) -> float | None:
    v = q.get("value")
    if not isinstance(v, (int, float)) or q.get("unit") not in _LENGTH:
        return None
    return float(v) * _LENGTH[q["unit"]]


def _as_mm(q) -> float | None:
    m = _as_m(q)
    return None if m is None else m * 1000.0


_TRACK_KEYS = {"basis", "gate_basis", "provenance", "evidence", "calibration_example"}


def _forbidden_track_problems(node, table, where) -> list:
    """R3: an unrun research track (PRX-4..9) is context, never gate authority."""
    banned = [str(t).upper() for t in (table.get("gate_basis_forbidden_tracks") or ())]
    if not banned:
        return []
    out = []
    for path, val in _walk(node):
        if isinstance(val, str) and path.split(".")[-1].split("[")[0] in _TRACK_KEYS:
            for m in re.finditer(r"PRX[-_ ]?(\d+)", val.upper()):
                if f"PRX-{m.group(1)}" in banned:
                    out.append(f"{where} {path}: cites unrun track PRX-{m.group(1)} as a basis (order R3)")
    return out


# --- layer graph ---------------------------------------------------------------------------------------------------

def _over_edges(doc):
    for r in doc["layer_relations"]["relations"]:
        if r["relation"] == "OVER":
            yield r["upper"], r["lower"]


def layer_contradictions(records: Iterable[Mapping]) -> list:
    """Global OVER relations must be acyclic across all given records; a local crossing may reorder only AT its place,
    and two crossings at the same place must agree."""
    out = []
    edges = {}
    for rec in records:
        for u, lo in _over_edges(rec):
            if u == lo:
                out.append(f"{rec['identity']['item_id']}: {u} is OVER itself")
            edges.setdefault(u, set()).add(lo)
    color = {}

    def visit(n, stack):
        color[n] = 1
        for m in edges.get(n, ()):
            if color.get(m) == 1:
                out.append("layer order is cyclic: " + " > ".join(stack + [n, m]))
            elif color.get(m) is None:
                visit(m, stack + [n])
        color[n] = 2

    for n in list(edges):
        if color.get(n) is None:
            visit(n, [])
    at_orders = {}
    for rec in records:
        for c in rec["layer_relations"]["local_crossings"]:
            if len(set(c["order"])) != len(c["order"]):
                out.append(f"crossing {c['id']} lists an element twice")
            prev = at_orders.get(c["at"])
            if prev is not None:
                a, b = prev, c["order"]
                common = [x for x in a if x in b]
                if [x for x in a if x in common] != [x for x in b if x in common]:
                    out.append(f"two crossings at {c['at']} disagree on order: {a} vs {b}")
            at_orders[c["at"]] = c["order"]
    return out


# --- record-level checks ---------------------------------------------------------------------------------------------

def _anchor_ids(doc) -> set:
    return {a["id"] for a in doc["anchors"]}


def record_refusals(doc, plan, table, *, foundation=None, allocation=None, expected_body_sha256=None,
                    other_records=()) -> list:
    """Every reason the record cannot be trusted, as (code, text) pairs. Empty list = coherent."""
    pdoc = getattr(plan, "document", plan)
    out = []
    try:
        validate_against(doc, INTENT_SCHEMA_FILE, Path(__file__).resolve().parents[2], path="intent record")
    except ContractError as exc:
        return [(SCHEMA, "; ".join((exc.problems or [str(exc)])[:6]))]
    ident = doc["identity"]
    if ident["product"] != pdoc.get("avatar_id"):
        out.append((WRONG_PRODUCT, f"record is bound to product {ident['product']!r}; the plan is {pdoc.get('avatar_id')!r}"))
    if ident["lineage_id"] != pdoc.get("lineage_id"):
        out.append((WRONG_PRODUCT, f"record lineage {ident['lineage_id']!r} differs from the plan's {pdoc.get('lineage_id')!r}"))
    if ident["component_id"] != pdoc.get("component_id"):
        out.append((WRONG_PRODUCT, f"record component {ident['component_id']!r} is not the plan's {pdoc.get('component_id')!r}"))
    if expected_body_sha256 is None and allocation and allocation.get("avatar") == ident["product"]:
        expected_body_sha256 = (allocation.get("bound_to") or {}).get("body_npz_sha256")
    if expected_body_sha256 and ident["body"]["sha256"] != expected_body_sha256:
        out.append((WRONG_BODY, f"record body {ident['body']['sha256'][:12]} is not the bound body {expected_body_sha256[:12]}"))
    if foundation is not None and ident["length_unit"] != getattr(foundation, "units", ident["length_unit"]):
        out.append((UNIT_INCONSISTENT, f"record length unit {ident['length_unit']!r} differs from the foundation's {foundation.units!r}"))

    # units: dimension agreement, plausibility, leg_units only against landmarks
    for path, q in _quantities(doc):
        unit, val = q["unit"], q["value"]
        if q["binding"] == "UNIVERSAL":
            out.append((UNIVERSAL_CONSTANT, f"{path}: a universal constant is refused (landmark-bound or product-bound only)"))
        if unit == "leg_units" and q["binding"] not in ("LANDMARK", "UNKNOWN"):
            out.append((UNIT_INCONSISTENT, f"{path}: leg_units are measured against body landmarks, binding {q['binding']!r}"))
        if unit in ("tris", "count") and isinstance(val, (int, float)) and float(val) != int(val):
            out.append((UNIT_INCONSISTENT, f"{path}: a {unit} value must be a whole number, not {val}"))
        if unit == "m" and isinstance(val, (int, float)) and abs(val) > 5:
            out.append((UNIT_INCONSISTENT, f"{path}: {val} m is implausible for a garment parameter (millimetres written as metres?)"))
        if val == "UNKNOWN" and q["binding"] != "UNKNOWN":
            out.append((UNIT_INCONSISTENT, f"{path}: an UNKNOWN value must carry binding UNKNOWN, not {q['binding']!r}"))
        unc = q.get("uncertainty")
        if unc and _DIMENSION[unc["unit"]] != _DIMENSION[unit]:
            out.append((UNIT_INCONSISTENT, f"{path}: uncertainty unit {unc['unit']!r} is a different dimension from {unit!r}"))

    # anchors
    vocab = table.get("landmark_vocabulary") or {}
    interfaces = set(getattr(foundation, "interfaces", None) or ()) if foundation is not None else None
    ids = _anchor_ids(doc)
    for a in doc["anchors"]:
        lm = a["landmark"]
        if lm not in vocab and not (interfaces and lm in interfaces):
            out.append((UNKNOWN_ANCHOR, f"anchor {a['id']!r} names landmark {lm!r}, which is neither in the capability table nor a foundation interface"))
        elif lm in vocab and vocab[lm].get("kind") == "crosscheck_only" and "derived_from" not in a:
            out.append((UNKNOWN_ANCHOR, f"anchor {a['id']!r}: landmark {lm!r} is a cross-check only and cannot be an input without a derivation"))
        d = a.get("derived_from")
        if d:
            for ref in [d["base"], *d["scale_by"]]:
                if ref not in vocab:
                    out.append((UNKNOWN_ANCHOR, f"anchor {a['id']!r} derives from {ref!r}, which is not a known landmark"))
    region_ids = [r["id"] for r in doc["regions"]]
    if len(set(region_ids)) != len(region_ids):
        out.append((SCHEMA, "region ids are not unique (persistent ids must be)"))
    for r in doc["regions"]:
        ext = r.get("extent") or {}
        for end in ("from", "to"):
            ref = ext.get(end)
            if isinstance(ref, str) and ref not in ids:
                out.append((UNKNOWN_ANCHOR, f"region {r['id']!r} extent.{end} names anchor {ref!r}, which the record does not declare"))
        if r.get("attachment_seat") and r["attachment_seat"] not in ids:
            out.append((UNKNOWN_ANCHOR, f"region {r['id']!r} attachment seat {r['attachment_seat']!r} is not a declared anchor"))
        cls = set(r["behavior_classes"])
        for pair in table.get("incompatible_behaviors_within_one_region") or ():
            if set(pair) <= cls:
                out.append((INCOMPATIBLE_BEHAVIORS, f"region {r['id']!r} declares {sorted(cls)}: {pair[0]} and {pair[1]} cannot share one region; split it"))
    for o in doc["openings_and_connections"]:
        if o.get("anchor") and o["anchor"] not in ids:
            out.append((UNKNOWN_ANCHOR, f"opening/connection {o['id']!r} names anchor {o['anchor']!r}, which is not declared"))
        if o.get("region") and o["region"] not in region_ids:
            out.append((SCHEMA, f"opening/connection {o['id']!r} names region {o['region']!r}, which is not declared"))
    for s in doc["shape_targets"]["silhouettes"]:
        if s["region"] not in region_ids:
            out.append((SCHEMA, f"silhouette names region {s['region']!r}, which is not declared"))
    for c in doc["layer_relations"]["local_crossings"]:
        if c["at"] not in ids and c["at"] not in region_ids:
            out.append((UNKNOWN_ANCHOR, f"crossing {c['id']!r} is at {c['at']!r}, which is neither a region nor an anchor"))

    # layers (this record + any others given)
    for t in layer_contradictions([doc, *other_records]):
        out.append((CONTRADICTORY_LAYERS, t))

    # R3
    for t in _forbidden_track_problems(doc, table, "record"):
        out.append((UNRUN_TRACK_BASIS, t))

    # budget against the allocation contract
    if allocation:
        rows = {p["id"]: p for p in allocation.get("pieces") or ()}
        b = doc["qualification"]["budget"]
        row = rows.get(b["allocation_row"])
        if row is None:
            out.append((BUDGET_MISMATCH, f"allocation row {b['allocation_row']!r} does not exist"))
        elif b["item_tris"]["value"] != row.get("delivery_tris"):
            out.append((BUDGET_MISMATCH, f"item budget {b['item_tris']['value']} differs from the allocation row's {row.get('delivery_tris')}"))
        total = allocation_total(allocation)
        if total is not None and b["plan_total_tris"]["value"] != total:
            out.append((BUDGET_MISMATCH, f"plan total {b['plan_total_tris']['value']} differs from the allocation's {total}"))

    # claimed state vs the table (state is derived, never read from the record)
    rr = doc["route_request"]
    route = next((r for r in table.get("routes") or () if r["id"] == rr["route_id"]), None)
    if route is not None and rr["claimed_state"] == "VERIFIED_FOR_PROFILE":
        if route.get("state") != "VERIFIED_FOR_PROFILE" or not route.get("qualification"):
            out.append((CLAIM_NOT_QUALIFIED, f"record claims VERIFIED_FOR_PROFILE for {route['id']!r}; the table state is {route.get('state')!r} with no qualification record"))
    return out


def allocation_total(allocation) -> int | None:
    try:
        fixed = sum(int(f.get("tris") or 0) for f in allocation["fixed"])
        reserve = sum(int(r.get("tris") or 0) for r in allocation.get("reserves") or () if r.get("counted_against_limit"))
        pieces = sum(int(p["delivery_tris"]) for p in allocation["pieces"])
    except (KeyError, TypeError, ValueError):
        return None
    return fixed + reserve + pieces


# --- the frozen rulings (R2) ----------------------------------------------------------------------------------------

def _regions(doc, zone_kind):
    return [r for r in doc["regions"] if r["zone_kind"] == zone_kind]


def _get_path(doc, path):
    cur = doc
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _check_ruling(check, doc):
    """Return None when the record satisfies the check, else a short reason."""
    k = check["kind"]
    if k == "connection_equals":
        c = next((o for o in doc["openings_and_connections"] if o["id"] == check["connection"]), None)
        if c is None:
            return f"no connection {check['connection']!r} is declared"
        return None if c.get(check["field"]) == check["value"] else f"connection {check['connection']}.{check['field']} is {c.get(check['field'])!r}, ruling says {check['value']!r}"
    if k == "budget_equals":
        v = doc["qualification"]["budget"]["item_tris"]["value"]
        return None if v == check["value"] else f"item budget is {v}, ruling says {check['value']}"
    if k == "plan_total_equals":
        v = doc["qualification"]["budget"]["plan_total_tris"]["value"]
        return None if v == check["value"] else f"plan total is {v}, ruling says {check['value']}"
    if k == "caps_only_in_zone":
        bad = [f"{r['id']}:{c['kind']}" for r in doc["regions"] for c in r.get("constraints") or ()
               if c["kind"] in check["cap_kinds"] and r["zone_kind"] != check["zone_kind"]]
        return None if not bad else f"caps applied outside the {check['zone_kind']} zone: {bad}"
    if k == "zone_has_constraint":
        zs = _regions(doc, check["zone_kind"])
        bad = [r["id"] for r in zs if not any(c["kind"] == check["constraint"] and c.get("reference") == check["reference"] for c in r.get("constraints") or ())]
        return None if not bad else f"{check['zone_kind']} regions without a {check['constraint']} on {check['reference']}: {bad}"
    if k == "field_equals":
        v = _get_path(doc, check["path"])
        return None if v == check["value"] else f"{check['path']} is {v!r}, ruling says {check['value']!r}"
    if k == "no_universal_binding":
        bad = [p for p, q in _quantities(doc) if q["binding"] == "UNIVERSAL"]
        return None if not bad else f"universal constants: {bad}"
    if k == "anchor_formula":
        a = next((x for x in doc["anchors"] if x["id"] == check["anchor"]), None)
        if a is None:
            return f"anchor {check['anchor']!r} is not declared"
        d = a.get("derived_from")
        if not d or d["base"] != check["base"] or list(d["scale_by"]) != list(check["scale_by"]):
            return f"anchor {check['anchor']} is not derived from {check['base']} scaled by {check['scale_by']}"
        if d["factor"]["value"] != check["factor"] or d["factor"]["unit"] != "leg_units":
            return f"anchor factor is {d['factor']['value']} {d['factor']['unit']}, ruling says {check['factor']} leg_units"
        off = a.get("designed_offset")
        if off is None or abs((_as_m(off) if _as_m(off) is not None else -1) - check["offset_m"]) > 1e-9:
            return f"designed offset is not {check['offset_m']} m"
        unc = a.get("uncertainty")
        if unc is None or _as_m(unc) is None or abs(_as_m(unc) - check["uncertainty_m"]) > 1e-9:
            return f"anchor uncertainty is not +-{check['uncertainty_m']} m"
        if a.get("is_anatomical_landmark") is not False:
            return "the garment waistline must be declared NOT the anatomical waist"
        wb = _regions(doc, "fitted_waistband")
        if not wb or any((r.get("extent") or {}).get("to") != check["anchor"] for r in wb):
            return "the fitted waistband region does not end at the landmark rim (the trousers alone must reach it)"
        return None
    if k == "zone_construction":
        bad = {}
        for zone, want in check["zones"].items():
            for r in _regions(doc, zone):
                if r["construction"] != want:
                    bad[r["id"]] = r["construction"]
            if not _regions(doc, zone):
                bad[zone] = "MISSING"
        return None if not bad else f"zones not constructed as ruled: {bad}"
    if k == "layer_over":
        rel = next((r for r in doc["layer_relations"]["relations"] if r["upper"] == check["upper"] and r["lower"] == check["lower"] and r["relation"] == "OVER"), None)
        if rel is None:
            return f"{check['upper']} is not OVER {check['lower']}"
        if rel.get("fitted_over") != check["fitted_over"]:
            return f"sash is fitted over {rel.get('fitted_over')!r}, ruling says {check['fitted_over']!r}"
        mm = _as_mm(rel["overlap_min"]) if rel.get("overlap_min") else None
        if mm is None or mm < check["overlap_min_mm"]:
            return f"overlap minimum is {mm} mm, ruling needs at least {check['overlap_min_mm']}"
        if not any(c["at"] == check["knot_crossing_at"] for c in doc["layer_relations"]["local_crossings"]):
            return f"no local crossing order at {check['knot_crossing_at']}"
        return None
    if k == "region_equals":
        r = next((x for x in doc["regions"] if x["id"] == check["region"]), None)
        if r is None:
            return f"region {check['region']!r} is not declared"
        if r["construction"] != check["construction"] or r.get("hanging_layer") is not check["hanging_layer"]:
            return f"region {check['region']} is {r['construction']}/hanging={r.get('hanging_layer')}"
        return None
    if k == "source_sha":
        v = doc["authority"]["source"]["sha256"]
        return None if v == check["sha256"] else f"source sha256 {v[:12]} is not the ruled {check['sha256'][:12]}"
    return f"unknown check kind {k!r}"


def frozen_ruling_violations(doc, frozen) -> list:
    """Every frozen ruling the record disagrees with, as (ruling id, reason). An empty list means it reproduces them."""
    item = doc["identity"]["item_id"]
    out = []
    for r in frozen["rulings"]:
        if r["applies_to"] not in ("*", item):
            continue
        why = _check_ruling(r["check"], doc)
        if why:
            out.append((r["id"], why))
    return out


# --- route predicates ---------------------------------------------------------------------------------------------------

def _p_landmarks_cuff_crotch(doc):
    lm = {a["landmark"] for a in doc["anchors"]}
    return None if {"z_cuff", "z_crotch"} <= lm else "anchors must include z_cuff and z_crotch"


def _p_profile_each_drape(doc):
    gated = {s["region"] for s in doc["shape_targets"]["silhouettes"]}
    bad = []
    for r in doc["regions"]:
        if "loose_drape" in r["behavior_classes"]:
            has_gate = any(c["kind"] == "profile_gate" for c in r.get("constraints") or ())
            if not has_gate or (r["id"] not in gated and r["zone_kind"] != "bridge"):
                bad.append(r["id"])
    return None if not bad else f"loose_drape regions without a profile gate and a matched silhouette: {bad}"


def _p_bridge_declared(doc):
    ok = any(o["kind"] == "bridge" and o.get("bridging") in ("ALLOWED", "FORBIDDEN") for o in doc["openings_and_connections"])
    return None if ok else "no crotch/span bridge is declared (bridging ALLOWED or FORBIDDEN)"


def _p_caps_only_fitted(doc):
    bad = [r["id"] for r in doc["regions"] for c in r.get("constraints") or ()
           if c["kind"] in ("source_distance_cap", "standoff_cap") and r["zone_kind"] != "fitted_waistband"]
    return None if not bad else f"source/standoff caps outside the fitted waistband zone: {bad}"


def _p_rim_alone(doc):
    wb = _regions(doc, "fitted_waistband")
    ids = {a["id"]: a for a in doc["anchors"]}
    ok = bool(wb) and all(isinstance((r.get("extent") or {}).get("to"), str) and "derived_from" in ids.get(r["extent"]["to"], {}) for r in wb)
    return None if ok else "the fitted waistband must end at a landmark-derived rim anchor (the trousers alone reach it)"


def _p_substrate_over(doc):
    me = doc["identity"]["item_id"]
    sub = doc["layer_relations"]["substrate"]
    ok = sub != "body" and any(r["upper"] == me and r["lower"] == sub and r["relation"] == "OVER" for r in doc["layer_relations"]["relations"])
    return None if ok else "a wrap needs an OVER relation to a garment substrate (not the bare body)"


def _p_overlap(doc):
    me = doc["identity"]["item_id"]
    for r in doc["layer_relations"]["relations"]:
        if r["upper"] == me and r["relation"] == "OVER" and r["lower"] == doc["layer_relations"]["substrate"]:
            v = (r.get("overlap_min") or {}).get("value")
            return None if isinstance(v, (int, float)) and v > 0 else "overlap_min must be a positive number"
    return "no OVER relation carries an overlap minimum"


def _p_constructed(doc):
    bad = [r["id"] for r in doc["regions"] if r["zone_kind"] in ("drape", "knot", "tails") and r["construction"] != "OWNED_CONSTRUCTED"]
    return None if not bad else f"drape/knot/tails must be OWNED_CONSTRUCTED, not cut from the source: {bad}"


def _p_knot_crossing(doc):
    for r in _regions(doc, "knot"):
        if not any(c["at"] == r["id"] for c in doc["layer_relations"]["local_crossings"]):
            return f"knot region {r['id']!r} has no local crossing order"
    return None


def _rigid_regions(doc):
    return [r for r in doc["regions"] if "rigid" in r["behavior_classes"]]


def _p_rigid_dims(doc):
    bad = [r["id"] for r in _rigid_regions(doc) if not r.get("rigid_dimensions")]
    return None if _rigid_regions(doc) and not bad else f"rigid regions without rigid_dimensions: {bad or 'no rigid region'}"


def _p_bone(doc):
    bad = [r["id"] for r in _rigid_regions(doc) if not r.get("bone_owner")]
    return None if not bad else f"rigid regions without a bone owner: {bad}"


def _p_seat(doc):
    bad = [r["id"] for r in _rigid_regions(doc) if not r.get("attachment_seat")]
    return None if not bad else f"rigid regions without an attachment seat: {bad}"


def _p_clearance(doc):
    bad = [r["id"] for r in _rigid_regions(doc) if not any(c["kind"] == "clearance_floor" for c in r.get("constraints") or ())]
    return None if not bad else f"rigid regions without a clearance floor: {bad}"


PREDICATES = {
    "landmark_anchors_cuff_crotch": _p_landmarks_cuff_crotch,
    "profile_target_for_each_drape_region": _p_profile_each_drape,
    "bridge_declared": _p_bridge_declared,
    "caps_only_in_fitted_zone": _p_caps_only_fitted,
    "trousers_alone_reaches_rim": _p_rim_alone,
    "substrate_relation_over": _p_substrate_over,
    "overlap_minimum_declared": _p_overlap,
    "constructed_regions_not_cut_from_source": _p_constructed,
    "local_crossing_for_knot": _p_knot_crossing,
    "rigid_dimensions_for_each_rigid_region": _p_rigid_dims,
    "bone_owner_for_each_rigid_region": _p_bone,
    "attachment_seat_for_each_rigid_region": _p_seat,
    "clearance_floor_declared": _p_clearance,
}


# --- the selector -------------------------------------------------------------------------------------------------------

def _refuse(items) -> RouteRefusal:
    items = list(items)
    code, reason = items[0]
    return RouteRefusal(code, reason, tuple(items[1:]))


def select_route(plan, intent, *, capabilities, frozen=None, foundation=None, allocation=None,
                 expected_body_sha256=None, other_records=()) -> RouteSelection | RouteRefusal:
    """Consume a component plan and an intent record; return the supported route or a typed refusal.

    No candidate geometry is read or changed.  There is no default route: when the record is absent, invalid or names
    a route that does not carry its item kind, the result is a refusal and nothing falls through to a fitter.
    """
    pdoc = getattr(plan, "document", plan)
    kind = pdoc.get("kind")
    if kind not in ("garment", "item"):
        return RouteRefusal(NOT_APPLICABLE, f"component {pdoc.get('component_id')!r} is {kind!r}; item routes exist only for garments and items "
                            "(its legacy contract is unchanged)")
    if intent is None:
        return RouteRefusal(INTENT_ABSENT, f"component {pdoc.get('component_id')!r} has no intent record; every garment/item route requires intent and "
                            "none is selected by default (a generic fitting default is never substituted)")
    found = record_refusals(intent, plan, capabilities, foundation=foundation, allocation=allocation,
                            expected_body_sha256=expected_body_sha256, other_records=other_records)
    if found and found[0][0] == SCHEMA:
        return _refuse(found)
    if frozen is not None:
        for rid, why in frozen_ruling_violations(intent, frozen):
            found.append((FROZEN_RULING, f"{rid}: {why}"))
    rr = intent["route_request"] if "route_request" in intent else {}
    route = next((r for r in capabilities.get("routes") or () if r["id"] == rr.get("route_id")), None)
    ident = intent["identity"]
    if route is None:
        found.append((UNKNOWN_ROUTE, f"route {rr.get('route_id')!r} is not in the capability table"))
    else:
        if ident["item_kind"] not in route["item_kinds"]:
            unsupported = (capabilities.get("unsupported_item_kinds") or {}).get(ident["item_kind"])
            found.append((NO_ROUTE_FOR_KIND, f"route {route['id']!r} carries {route['item_kinds']}, not item kind {ident['item_kind']!r}"
                          + (f" ({unsupported})" if unsupported else "")))
        else:
            allowed = set(route["region_behavior_classes"])
            for r in intent["regions"]:
                extra = set(r["behavior_classes"]) - allowed
                if extra:
                    found.append((UNSUPPORTED_REGION_BEHAVIOR, f"region {r['id']!r} behaves as {sorted(extra)}, which route {route['id']!r} cannot carry"))
            for pred in route["requires"]:
                why = PREDICATES[pred](intent)
                if why:
                    found.append((REQUIRED_FIELD_MISSING, f"{pred}: {why}"))
    if found:
        return _refuse(found)
    unknown = tuple(p for p, q in _quantities(intent) if q["value"] == "UNKNOWN")
    regions = {r["id"]: tuple(r["behavior_classes"]) for r in intent["regions"]}
    expl = (f"{ident['item_id']} ({ident['item_kind']}) -> route {route['id']} [{route['state']}]. Suits because: {route['why_suits']} "
            f"Cannot solve: {'; '.join(route['cannot_solve'])}. {len(unknown)} parameter(s) remain UNKNOWN and are not defaulted.")
    return RouteSelection(route_id=route["id"], state=route["state"], item_id=ident["item_id"], why_suits=route["why_suits"],
                          cannot_solve=tuple(route["cannot_solve"]), regions=regions, unknown_values=unknown,
                          unknowns=tuple(intent["unknowns"]), explanation=expl)
