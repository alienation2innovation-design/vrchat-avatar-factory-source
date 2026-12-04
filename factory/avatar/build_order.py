"""BODY_FIRST_LAYERED_OUTFIT/1 (Gary, 2026-10-12): every avatar starts with just the body; clothing is designed and added as separate parts; then a quick assembly.

    "Clothes are built on a finished body. A generated clothed model is a design reference, never a production body or production garment."

Contract: `contracts/workflow/avatar-build-order.json`.  This module holds the six refusals as PURE functions (data in, problem list out) so each has a must-fail fixture, and two thin entry points that the
existing launcher and stage policy call (`garment_schedule.refuse_if_blocked`, `tools/lb_qa` via `require_for_job`).  It extends those; it is not a parallel system.

  1. production of a garment/accessory needs every touched body region BASE_APPROVED in the frozen base (hash-bound Gary verdict); design-option blockouts are allowed and must be labelled
  2. a base body is refused if it carries a garment material slot, a legacy clothing texture hash, or a fused-clothing region the product declares
  3. a DESIGN_REFERENCE is refused as a production body or part (proportion/measurement use is allowed only for regions declared unclothed in that source)
  4. a garment lane is refused when the product has no layer contract
  5. removal of covered body faces is refused outside the assembly stage
  6. assembly is refused unless every linked part is Gary-approved and the inventory gate is clean
  7. GARMENT FREEZE (Gary, 2026-10-12, Lord Z): while a product declares `garment_freeze` and its base is not fully BASE_APPROVED, EVERY garment-family stage is refused, design blockouts included.
     The single critical path is BASE-v1 body -> Gary's per-region approval -> parts -> assembly; a blocked lane never sends work back to a garment.
  8. DESIGN-PACK GATE (Gary, 2026-10-12): no garment is modeled (blockout or production) without a Gary-approved, hash-bound multidirectional design pack for that part, generated before modeling
     and showing the garment on the approved BASE-v1 body.  Generated images are visual authority once approved; they are not proof the 3D garment was built correctly.

Records are evidence, live state is derived: a base-approvals record that names no frozen hash, or a verdict bound to a different hash, approves NOTHING.
"""
from __future__ import annotations

import json
from pathlib import Path

CONTRACT_REL = "contracts/workflow/avatar-build-order.json"
BUILD_ORDER_ID = "BODY_FIRST_LAYERED_OUTFIT/1"
DESIGN_REFERENCE, BASE_BODY, PART = "DESIGN_REFERENCE", "BASE_BODY", "PART"
CLASSES = (DESIGN_REFERENCE, BASE_BODY, PART)
REGIONS = ("head", "arms_hands", "torso", "legs_feet")
FINE_REGION_ROLLUP = {
    "head": ("head",),
    "arms_hands": ("arms", "hands"),
    "torso": ("torso-back-pelvis", "neck-shoulders", "tail"),
    "legs_feet": ("legs", "feet"),
}
DESIGN_LABEL = "PENDING_GARY_DESIGN_APPROVAL"
APPROVED = "BASE_APPROVED"
AUTONOMOUS_END_REVIEW = "AUTONOMOUS_END_REVIEW"
PER_REGION = "PER_REGION"
SHA_LEN = 64


class BuildOrderRefused(RuntimeError):
    pass


def _sha(x) -> bool:
    return isinstance(x, str) and len(x) == SHA_LEN and all(c in "0123456789abcdef" for c in x)


def load_contract(repo_root) -> dict:
    return json.loads((Path(repo_root) / CONTRACT_REL).read_text("utf-8"))


def policy_of(project: dict) -> dict:
    return project.get("build_order_policy") or {}


def applies(project: dict) -> bool:
    return project.get("build_order") == BUILD_ORDER_ID


def approval_mode(project: dict | None) -> str:
    return (project or {}).get("approval_mode", PER_REGION)


def approval_problems(verdict: dict, expected_sha256: str, project: dict | None,
                      repo_root=None) -> list[str]:
    if not isinstance(verdict, dict):
        return ["approval verdict is missing"]
    if verdict.get("by") == "Gary":
        if not verdict.get("utc") or not verdict.get("record"):
            return ["Gary verdict has no utc/record"]
        if verdict.get("sha256") != expected_sha256:
            return ["Gary verdict is bound to different bytes"]
        return []
    if approval_mode(project) != AUTONOMOUS_END_REVIEW:
        return ["PER_REGION mode requires a Gary verdict"]
    from factory.avatar import automated_judge
    return automated_judge.verdict_problems(
        verdict, candidate_sha256=expected_sha256, repo_root=repo_root)


# ---------------------------------------------------------------- stage vocabulary
def family_of_stage(stage: str, contract: dict) -> tuple:
    """Garment families a stage constructs: the existing schedule's table first, then `<family>-<kind>` for the families the contract names."""
    from factory.avatar import garment_schedule as GS
    fams = GS.families_of(stage)
    if fams:
        return tuple(fams)
    host = (contract.get("host_garment_stages") or {}).get(stage)      # the S6 host writers (tools/phase/*), named in the contract, not guessed from the writer's name
    if host:
        return tuple(host)
    head = stage.split("-")[0]
    return (head,) if head in contract["family_regions"] else ()


def is_design_stage(stage: str, contract: dict, job=None) -> bool:
    if isinstance(job, dict) and job.get("design_option") is True:
        return True
    return any(stage.endswith(s) for s in contract["design_stage_suffixes"])


def regions_touched(stage: str, contract: dict, job=None) -> list:
    if isinstance(job, dict) and job.get("regions"):
        return sorted(set(job["regions"]))
    out = set()
    for f in family_of_stage(stage, contract):
        out |= set(contract["family_regions"].get(f, ()))
    return sorted(out)


# ---------------------------------------------------------------- gate 1
def base_region_problems(approvals: dict, regions, project: dict | None = None,
                         repo_root=None) -> list:
    """Every region the part touches must be BASE_APPROVED in a FROZEN base, by a Gary verdict bound to that base's hash."""
    if not isinstance(approvals, dict) or not approvals:
        return ["no base-approvals record: no base body is frozen, so no body region is BASE_APPROVED"]
    base = approvals.get("base") or {}
    out = []
    if not _sha(base.get("sha256")) or base.get("frozen") is not True:
        out.append("the base body is not frozen and hashed (base.sha256 / base.frozen): a production part has nothing to be fitted to")
    for r in regions:
        fine = approvals.get("fine_regions") or {}
        for child in FINE_REGION_ROLLUP.get(r, ()):
            child_rec = fine.get(child)
            if not isinstance(child_rec, dict) or child_rec.get("state") != APPROVED:
                out.append(
                    f"fine region {child!r} in coarse region {r!r} is "
                    f"{((child_rec or {}).get('state') or 'not recorded')!r}, not {APPROVED}")
        rec = (approvals.get("regions") or {}).get(r)
        if not isinstance(rec, dict) or rec.get("state") != APPROVED:
            out.append(f"region {r!r} is {((rec or {}).get('state') or 'not recorded')!r}, not {APPROVED}")
            continue
        v = rec.get("verdict")
        for problem in approval_problems(v, base.get("sha256"), project, repo_root):
            out.append(f"region {r!r}: {problem}")
    return out


def freeze_problems(project: dict, approvals: dict) -> list:
    fz = policy_of(project).get("garment_freeze")
    if not fz:
        return []
    unapproved = [r for r in REGIONS if base_region_problems(approvals, [r], project)]
    if not unapproved:
        return []
    return [f"GARMENT FREEZE ({fz.get('set_by', 'Gary')}): every garment-family stage is refused until BASE-v1 is approved region by region; not yet approved: {unapproved}. The critical path is BASE-v1 only."]


def design_pack_problems(repo_root, product: str, family: str,
                         project: dict | None = None) -> list:
    """A Gary-approved design pack bound by hash must exist for the part before any modeling.  Record: avatar-projects/<product>/designs/design-pack-approvals.json {packs: {<family>: {status, pack_sha256, approved_by, approved_utc, record, contains}}}"""
    p = Path(repo_root) / "avatar-projects" / product / "designs" / "design-pack-approvals.json"
    rec = {}
    if p.is_file():
        try:
            rec = (json.loads(p.read_text("utf-8")).get("packs") or {}).get(family) or {}
        except ValueError:
            rec = {}
    need = ("front", "back", "side_left", "side_right", "three_quarter", "isolated", "fitted_to_base_v1", "trim_closeups", "named_colours_and_materials")
    out = []
    decision = rec.get("verdict") or ({"by": rec.get("approved_by"),
                                       "utc": rec.get("approved_utc"),
                                       "record": rec.get("record"),
                                       "sha256": rec.get("pack_sha256")}
                                      if rec.get("approved_by") else {})
    if (rec.get("status") != "APPROVED" or
            not _sha(rec.get("pack_sha256")) or
            approval_problems(decision, rec.get("pack_sha256"), project, repo_root)):
        out.append(f"no Gary-approved design pack for {family!r}: a multidirectional image pack (status PENDING_GARY_DESIGN_APPROVAL until he approves its exact hash) must exist before any modeling")
    elif not set(need) <= set(rec.get("contains") or []):
        out.append(f"the approved design pack for {family!r} lacks views/sections {sorted(set(need) - set(rec.get('contains') or []))}")
    return out


def design_label_problems(job) -> list:
    if isinstance(job, dict) and job.get("label") != DESIGN_LABEL:
        return [f"a design-option blockout must be labelled {DESIGN_LABEL} (job label is {job.get('label')!r})"]
    return []


# ---------------------------------------------------------------- gate 2
def base_body_problems(body: dict, project: dict) -> list:
    """`body` = {materials: [slot names], texture_hashes: [...], cleaned_regions: [...]} measured from the candidate base."""
    pol = policy_of(project)
    gp = project.get("garment_policy") or {}
    slots = set(pol.get("garment_material_slots") or [])             # NOT garment_policy.changed_materials: that list includes the body's own skin material (LB_Beeruz_Body)
    legacy = set(pol.get("legacy_clothing_texture_hashes") or []) | set(gp.get("legacy_texture_hashes") or [])
    out = []
    for m in body.get("materials") or []:
        if m in slots:
            out.append(f"base body carries the garment material slot {m!r}")
    for h in body.get("texture_hashes") or []:
        if h in legacy:
            out.append(f"base body carries the legacy clothing texture {h[:12]}")
    cleaned = set(body.get("cleaned_regions") or [])
    for r in pol.get("fused_clothing_regions") or []:
        if r not in cleaned:
            out.append(f"base body still carries the fused clothing region {r!r} declared in PROJECT.json")
    return out


# ---------------------------------------------------------------- gate 3
def classification_of(project: dict, source_id: str):
    return ((policy_of(project).get("source_classification") or {}).get(source_id))


def source_use_problems(project: dict, source_id: str, use: str, regions=()) -> list:
    """use: production_body | production_part | design_reference | proportion_source."""
    rec = classification_of(project, source_id)
    if not isinstance(rec, dict) or rec.get("class") not in CLASSES:
        return [f"source {source_id!r} has no {'/'.join(CLASSES)} classification in PROJECT.json"]
    cls = rec["class"]
    if use in ("production_body", "production_part"):
        want = BASE_BODY if use == "production_body" else PART
        if cls != want:
            what = "a clothed generated model/design image" if cls == DESIGN_REFERENCE else f"a {cls}"
            return [f"{source_id!r} is {what} classified {cls}; it cannot be a {use.replace('_', ' ')} (needs {want}). Clothes are built on a finished body; a generated clothed model is a design reference."]
        if use == "production_body":
            bad = [r for r in regions if r not in (rec.get("regions") or [])]
            if bad:
                return [f"{source_id!r} is BASE_BODY only for {rec.get('regions')}, not {bad}"]
        return []
    if use == "design_reference":
        return []
    if use == "proportion_source":
        if cls != DESIGN_REFERENCE:
            return []
        bad = [r for r in regions if r not in (rec.get("unclothed_regions") or [])]
        if bad:
            return [f"{source_id!r} is a clothed design reference: it may supply proportions/measurements only for regions it declares unclothed ({rec.get('unclothed_regions') or []}), not {bad}"]
        return []
    return [f"unknown use {use!r}"]


# ---------------------------------------------------------------- gate 4
def layer_contract_problems(repo_root, product: str) -> list:
    p = Path(repo_root) / "avatar-projects" / product / "assembly" / "contract.json"
    if not p.is_file():
        return [f"product {product!r} has no layer contract ({p.relative_to(repo_root).as_posix()}): parallel parts have nothing to agree on"]
    try:
        c = json.loads(p.read_text("utf-8"))
    except ValueError as e:
        return [f"layer contract unreadable: {e}"]
    if not c.get("parts"):
        return ["the layer contract lists no parts"]
    return []


# ---------------------------------------------------------------- gate 5
def face_removal_problems(stage: str, job=None) -> list:
    wants = isinstance(job, dict) and (job.get("removes_covered_body_faces") or job.get("hide_covered_body_faces"))
    if wants and not stage.startswith("assembly"):
        return [f"stage {stage!r} removes/hides covered body faces; that is allowed only in the assembly stage, as a reversible record"]
    return []


# ---------------------------------------------------------------- gate 6
# Bake at assembly (Gary, 2026-10-19): a normal bake has edges wherever the baked surface ends.  Regions end at region boundaries; the body does not.  The normal map is baked once, on the
# whole assembled body, so every bake gate is an ASSEMBLY row; region gates judge geometry and silhouette.  Limits are the frozen torso ones, plus the 10 deg step limit.
ASSEMBLY_GATE_ROWS = ("parts_approved", "no_legacy_content", "no_unowned_visible_objects", "bake_reach", "bake_invalid_normals", "normal_map_step")
NORMAL_MAP_STEP_LIMIT_DEG = 10.0


def assembly_bake_problems(bake) -> list:
    """The assembly's bake rows.  `bake` = {invalid_normal_fraction, wrap_bound_reached_fraction, normal_map_step: {edges_over_limit, max_step_deg}} measured on the ONE bake of the whole assembled body
    (factory.avatar.c007_seamless.normal_map_discontinuity).  A bake that is missing a measurement fails: an unmeasured row is not a pass."""
    from factory.avatar import c5_compat
    lim = c5_compat.TORSO_LIMITS
    out = []
    if not isinstance(bake, dict):
        return ["assembly bake: no bake measurement"]
    frac = bake.get("invalid_normal_fraction")
    if frac is None or frac > lim["invalid_normal_fraction"]:
        out.append(f"assembly bake: invalid normal fraction {frac!r} > {lim['invalid_normal_fraction']}")
    reach = bake.get("wrap_bound_reached_fraction")
    if reach is None or reach < lim["wrap_bound_reached_fraction"]:
        out.append(f"assembly bake: reach {reach!r} < {lim['wrap_bound_reached_fraction']}")
    step = bake.get("normal_map_step")
    if not isinstance(step, dict) or step.get("max_step_deg") is None or step.get("edges_over_limit") is None:
        out.append("assembly bake: normal-map step not measured")
    elif step["edges_over_limit"] > 0 or step["max_step_deg"] > NORMAL_MAP_STEP_LIMIT_DEG:
        out.append(f"assembly bake: {step['edges_over_limit']} edges step the normal map by more than {NORMAL_MAP_STEP_LIMIT_DEG} deg (max {step['max_step_deg']:.1f})")
    return out


def assembly_problems(parts, inventory: dict, project: dict, repo_root=None, bake=None) -> list:
    """parts = [{id, approved_by, approved_sha256, part_sha256}], inventory = {objects: [{name, owner, texture_hashes}]}"""
    out = []
    if not parts:
        out.append("assembly links no parts")
    for p in parts:
        verdict = p.get("verdict") or ({"by": p.get("approved_by"),
                                        "utc": p.get("approved_utc", "legacy"),
                                        "record": p.get("record", "legacy"),
                                        "sha256": p.get("approved_sha256")}
                                       if p.get("approved_by") else {})
        problems = approval_problems(verdict, p.get("part_sha256"), project, repo_root)
        if problems:
            out.append(f"part {p.get('id')!r} is not approved: {problems}")
    gp = project.get("garment_policy") or {}
    legacy_objs = set(gp.get("legacy_garment_objects") or [])
    legacy_tex = set(gp.get("legacy_texture_hashes") or []) | set(policy_of(project).get("legacy_clothing_texture_hashes") or [])
    owned = {p.get("id") for p in parts}
    for o in inventory.get("objects") or []:
        n = o.get("name")
        if n in legacy_objs:
            out.append(f"legacy object {n!r} is in the assembly")
        for h in o.get("texture_hashes") or []:
            if h in legacy_tex:
                out.append(f"{n!r} carries the legacy texture {h[:12]}")
        if o.get("visible", True) and o.get("owner") not in owned and o.get("owner") != "BASE":
            out.append(f"unowned visible object {n!r}")
    if bake is not None:
        out += assembly_bake_problems(bake)
    return out


# ---------------------------------------------------------------- entry points
def clean_base_gate_problems(gate: dict) -> list:
    """A base body may be offered for per-region approval / freezing only with a clean-base gate that says BASE_CLEAN_READY (never MATERIAL_CLEAN_PASS alone)."""
    if not isinstance(gate, dict) or not gate:
        return ["no clean-base gate result: the base body has not been checked for legacy clothing content"]
    out = []
    if gate.get("base_verdict") != "BASE_CLEAN_READY":
        out.append(f"clean-base gate base_verdict is {gate.get('base_verdict')!r}, not BASE_CLEAN_READY (material verdict {gate.get('material_verdict')!r})")
    if gate.get("technical_verdict") != "BASE_CLEAN_TECHNICAL_PASS":
        out.append("clean-base gate has no BASE_CLEAN_TECHNICAL_PASS")
    for k in ("visual_defect_failures", "gary_verdict_failures", "temporary_data_failures"):
        if gate.get(k):
            out.append(f"clean-base gate {k}: {gate[k][:2]}")
    if gate.get("head_exempt") is not False:
        out.append("clean-base gate exempted or did not declare the head")
    return out


def load_approvals(repo_root, product: str) -> dict:
    p = Path(repo_root) / "avatar-projects" / product / "assembly" / "base-approvals.json"
    return json.loads(p.read_text("utf-8")) if p.is_file() else {}


def stage_problems(repo_root, project: dict, stage: str, job=None) -> list:
    """Problems that stop `stage` of `project` (empty = allowed).  Stages that construct no garment family are not this gate's business, except face removal."""
    # THE ROUTE comes first and applies to EVERY project, declared build order or not (factory/avatar/route.py): a generated avatar is on the appearance-preserving default route unless it says otherwise, and a
    # construction stage that route refuses needs an explicit custom-construction scope.  Without this a project that declared nothing would get no route at all.
    from factory.avatar import route as _ROUTE
    route_probs = _ROUTE.stage_problems(repo_root, project, stage, job)
    if not applies(project):
        return route_probs
    contract = load_contract(repo_root)
    out = route_probs + face_removal_problems(stage, job)
    if not family_of_stage(stage, contract):
        pre = contract.get("host_stage_prefix")
        if pre and stage.startswith(pre):                              # AC-2.1: an unknown stage of the garment host family must not fall through as "not a garment stage"
            out.append(f"unknown host stage {stage!r}: declare it under host_garment_stages in contracts/workflow/avatar-build-order.json (an unregistered writer is not admitted)")
        return out
    product = project["product_id"]
    approvals = load_approvals(repo_root, product)
    out += freeze_problems(project, approvals)
    out += layer_contract_problems(repo_root, product)
    for fam in family_of_stage(stage, contract):
        out += design_pack_problems(repo_root, product, fam, project)
    if is_design_stage(stage, contract, job):
        return out + design_label_problems(job)
    out += base_region_problems(approvals, regions_touched(stage, contract, job), project, repo_root)
    return out


def require_for_job(repo_root, product: str, stage: str, job=None) -> None:
    pj = Path(repo_root) / "avatar-projects" / product / "PROJECT.json"
    if not pj.is_file():
        return
    probs = stage_problems(repo_root, json.loads(pj.read_text("utf-8")), stage, job)
    if probs:
        raise BuildOrderRefused(f"{BUILD_ORDER_ID}: stage {stage!r}: " + " | ".join(probs))
