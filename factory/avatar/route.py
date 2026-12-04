"""The default route for generated avatars (contracts/workflow/avatar-route.json): appearance-preserving Meshy -> necessary mechanics -> early Unity -> gated local runtime.

    route.resolve(repo_root, project)          which route a project is on, and HOW it was selected (explicit / default / legacy-unreconciled / unselected)
    route.stage_problems(repo_root, project, stage, job)   the refusals the shared stage gate (build_order.stage_problems, so garment_schedule.refuse_if_blocked, tools/lb_qa and require_for_job) applies
    route.component_status(repo_root, project) per component: method trust and this avatar's own evidence, COMPUTED from files and hashes
    route.record_evidence(...)                 write a hash-bound per-avatar evidence record

Nothing here names an avatar.  Each avatar supplies its own source, measurements and evidence; no coordinate, weight, calibration value or verdict of one avatar is a default for another.
A route cannot be made trusted by editing a word: trust is computed (see the contract's trust_rule)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

CONTRACT_REL = "contracts/workflow/avatar-route.json"
DEFAULT_ROUTE = "APPEARANCE_PRESERVING_MESHY_MECHANICS/1"
LEGACY_ROUTE = "BODY_FIRST_LAYERED_OUTFIT/1"
EVIDENCE_SCHEMA = "af-route-evidence/1"
LEGACY_UNRECONCILED, UNSELECTED = "LEGACY_UNRECONCILED", "UNSELECTED"


class RouteRefused(Exception):
    pass


def load_contract(repo_root) -> dict:
    """the repo's own copy when it has one; otherwise the factory's (the route is factory policy that ships with the code, so a repo without a copy is not a repo without a route)"""
    p = Path(repo_root) / CONTRACT_REL
    if not p.is_file():
        p = Path(__file__).resolve().parents[2] / CONTRACT_REL
    return json.loads(p.read_text(encoding="utf-8"))


def _generated_3d_source(project: dict) -> bool:
    return any((s.get("kind") == "3d" and "meshy" in str(s.get("provider", "")).lower()) for s in (project.get("sources") or []) if isinstance(s, dict))


def scope_problems(scope, contract) -> list:
    if not isinstance(scope, dict):
        return ["a custom-construction scope must be an object"]
    out = ["custom scope missing %s" % f for f in contract["custom_scope_fields"] if not scope.get(f)]
    if scope.get("covers") and not isinstance(scope["covers"], list):
        out.append("custom scope `covers` must be a list of operations")
    return out


def resolve(repo_root, project: dict) -> dict:
    """{route, selected_by, custom_scopes, problems}"""
    contract = load_contract(repo_root)
    declared = project.get("route")
    if isinstance(declared, dict) and declared.get("id"):
        rid = declared["id"]
        probs = [] if rid in contract["routes"] else ["route %r is not defined in %s" % (rid, CONTRACT_REL)]
        scopes = list(declared.get("custom_construction_scopes") or [])
        for sc in scopes:
            probs += scope_problems(sc, contract)
        return {"route": rid, "selected_by": "PROJECT.json route (explicit)", "custom_scopes": scopes, "problems": probs}
    if project.get("build_order"):
        return {"route": LEGACY_UNRECONCILED, "selected_by": "project declares the older build_order and no route", "custom_scopes": [],
                "problems": ["the project declares build_order %s but no `route`: declare the route and the custom-construction scopes it really needs (explicit, with authority)" % project.get("build_order")]}
    if _generated_3d_source(project):
        return {"route": contract["default_route"], "selected_by": "factory default (the project's appearance source is a generated 3D model and it declares no route)", "custom_scopes": [], "problems": []}
    return {"route": UNSELECTED, "selected_by": "none", "custom_scopes": [],
            "problems": ["no route selected: the project declares no route, no build_order and no generated 3D source; declare its route in PROJECT.json before any construction stage"]}


def _construction_stage(repo_root, stage: str):
    from factory.avatar import build_order as BO
    fams = BO.family_of_stage(stage, BO.load_contract(repo_root))
    return bool(fams)


def stage_problems(repo_root, project: dict, stage: str, job=None) -> list:
    """Refusals for `stage`: a construction stage on a route that preserves the generated design, with no custom scope that covers it, or on no route at all."""
    contract = load_contract(repo_root)
    r = resolve(repo_root, project)
    out = list(r["problems"]) if (_construction_stage(repo_root, stage) or (job or {}).get("route_operation")) else []
    ops = set()
    if _construction_stage(repo_root, stage):
        ops.add(contract["routes"][DEFAULT_ROUTE]["construction_stage_operation"])
    if isinstance(job, dict) and job.get("route_operation"):
        ops.add(job["route_operation"])
    if r["route"] == DEFAULT_ROUTE or (r["route"] in contract["routes"] and r["route"] != LEGACY_ROUTE):
        refused = set(contract["routes"][r["route"]].get("refused_operations", []))
        for op in sorted(ops & refused):
            covered = [sc for sc in r["custom_scopes"] if not scope_problems(sc, contract) and op in (sc.get("covers") or [])]
            if not covered:
                out.append("stage %r asks for %r, which the default route (%s) refuses: it preserves the generated design and does only the necessary mechanics; declare a custom_construction_scope covering %r in PROJECT.json (with set_by and authority) if this construction was explicitly requested" % (stage, op, r["route"], op))
    return out


def require(repo_root, project: dict, stage: str, job=None) -> None:
    probs = stage_problems(repo_root, project, stage, job)
    if probs:
        raise RouteRefused("; ".join(probs))


# ------------------------------------------------------------------------------------------------ trust, computed
def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evidence_path(repo_root, product_id, component) -> Path:
    return Path(repo_root) / "avatar-projects" / product_id / "route-evidence" / (component + ".json")


def evidence_problems(repo_root, project: dict, component: str) -> list:
    """problems with THIS avatar's evidence record for `component` (empty = it is valid); a missing record is a problem"""
    pid = project.get("product_id")
    p = evidence_path(repo_root, pid, component)
    if not p.is_file():
        return ["no evidence record for %s in avatar-projects/%s/route-evidence/" % (component, pid)]
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return ["evidence record unreadable"]
    out = []
    if d.get("schema") != EVIDENCE_SCHEMA or d.get("component") != component or d.get("product_id") != pid:
        out.append("evidence record does not name this schema, component and product")
    subj = d.get("subject") or {}
    sp = Path(repo_root) / str(subj.get("path", ""))
    if not subj.get("path") or not sp.is_file():
        out.append("evidence subject file is missing")
    elif _sha(sp) != subj.get("sha256"):
        out.append("evidence subject bytes no longer match its sha256 (a record is evidence of the bytes it names, not of a later file)")
    if not d.get("measurements"):
        out.append("evidence carries no measurements of this avatar's own")
    return out


def _all_products(repo_root):
    base = Path(repo_root) / "avatar-projects"
    for pj in sorted(base.glob("*/PROJECT.json")) if base.is_dir() else []:
        try:
            yield json.loads(pj.read_text(encoding="utf-8"))
        except ValueError:
            continue


def _client_evidence_exists(repo_root, component) -> bool:
    for proj in _all_products(repo_root):
        if evidence_problems(repo_root, proj, component):
            continue
        d = json.loads(evidence_path(repo_root, proj["product_id"], component).read_text(encoding="utf-8"))
        if d.get("client_runtime_verified") is True and d.get("verified_in"):
            return True
    return False


def _recipe_experimental(repo_root, recipe_id) -> bool:
    """experimental unless the recipe BOTH no longer calls itself experimental AND passes the recipe system's own validation (factory.recipes.problems: its evidence and executables are checked); a status word alone never makes one trusted"""
    p = Path(repo_root) / "contracts" / "recipes" / (recipe_id + ".json")
    if not p.is_file():
        return True
    doc = json.loads(p.read_text(encoding="utf-8"))
    if str(doc.get("status", "")).upper().startswith("EXPERIMENTAL"):
        return True
    try:
        from factory import recipes
        return bool(recipes.problems(Path(repo_root), doc))
    except Exception:
        return True


def component_status(repo_root, project: dict) -> list:
    """per component: method status (TRUSTED / EXPERIMENTAL, computed) and whether THIS avatar has its own valid evidence"""
    contract = load_contract(repo_root)
    rows = []
    for c in contract["components"]:
        why = []
        missing = [f for f in c.get("code", []) if not (Path(repo_root) / f).is_file()]
        if missing:
            why.append("files missing: " + ", ".join(missing))
        needs = set(c.get("maturity_requires", [])) | ({"client_runtime"} if c["kind"] == "mechanics" else set())      # a mechanics component ALWAYS needs client evidence: removing the word from the contract does not remove the requirement
        for need in sorted(needs):
            if need == "client_runtime" and not _client_evidence_exists(repo_root, c["id"]):
                why.append("no hash-bound client-runtime evidence for this component exists on any avatar")
        if c["kind"] == "external":
            rows.append({"component": c["id"], "method_status": "EXTERNAL", "why_not_trusted": ["a paid external step: bounded consent from Gary, never started by the route"], "this_avatar": "n/a", "this_avatar_problems": [], "note": c.get("note")})
            continue
        method = "TRUSTED" if not why else "EXPERIMENTAL"
        if method == "TRUSTED" and c.get("code") and all(f.endswith(".md") for f in c["code"]):
            method = "DOCUMENTED"                                    # a written procedure with no executable behind it is documented, not trusted
        ev = evidence_problems(repo_root, project, c["id"])
        rows.append({"component": c["id"], "method_status": method, "why_not_trusted": why, "this_avatar": "EVIDENCED" if not ev else "UNPROVEN_FOR_THIS_AVATAR", "this_avatar_problems": ev, "note": c.get("note")})
    for rid in contract.get("recipes", []):
        exp = _recipe_experimental(repo_root, rid)
        rows.append({"component": "recipe:" + rid, "method_status": "EXPERIMENTAL" if exp else "TRUSTED", "why_not_trusted": ["the recipe describes itself as EXPERIMENTAL"] if exp else [], "this_avatar": "n/a", "this_avatar_problems": []})
    return rows


def record_evidence(repo_root, product_id, component, *, subject_path, measurements, recorded_by, client_runtime_verified=False, verified_in=None, notes=None) -> Path:
    contract = load_contract(repo_root)
    if component not in {c["id"] for c in contract["components"]}:
        raise RouteRefused("unknown component %r" % component)
    sp = Path(repo_root) / subject_path
    if not sp.is_file():
        raise RouteRefused("subject %s does not exist" % subject_path)
    if not measurements:
        raise RouteRefused("evidence needs this avatar's own measurements")
    d = {"schema": EVIDENCE_SCHEMA, "component": component, "product_id": product_id, "subject": {"path": str(subject_path).replace("\\", "/"), "sha256": _sha(sp)}, "measurements": measurements,
         "recorded_by": recorded_by, "client_runtime_verified": bool(client_runtime_verified), "verified_in": verified_in, "notes": notes}
    p = evidence_path(repo_root, product_id, component)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8", newline="\n")
    return p
