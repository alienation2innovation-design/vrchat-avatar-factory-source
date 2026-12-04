"""Obligation-specific coverage: technical readiness needs EVIDENCE FOR EACH applicable obligation of the avatar, not just the absence of recorded defects.

An obligation is `(item, kind)`; closing a defect on a component never covers the component.  Kinds and the evidence each one needs (all bound to the exact candidate sha256):
  appearance      an `af-inspection/1` document by an inspecting worker: every required view examined (image sha256 as shown to the worker), verdict CLEAN on all, bound to a capture run record of THIS candidate
  deformation     `af-evidence/1` MEASUREMENT covering "<item>|deformation" (pose measurements) with verdict PASS
  materials       `af-evidence/1` covering "<item>|materials"
  toggle          `af-evidence/1` covering "<item>|toggle" (the toggle regression row: the piece hides, nothing else moves)
  rig_movement    `af-evidence/1` covering "<item>|rig_movement"; with validator `arm_review/1` the evidence is instead a vr-motion review (motions.json) bound to the candidate whose whole-arm
                  coverage (factory.motion.arm_coverage, contracts/motion/arm-review-contract.json) is PASS
  export_budget   `af-evidence/1` covering "export|export_budget" (hashes, triangle budget, renderer limits)
  build           a Build & Test report with result PASS whose provenance_binding.candidate_blend.sha256 is the candidate
A MISSING item is UNVERIFIED (blocks technical readiness).  `runtime` obligations (client / headset / microphone / contacts) are listed as WAITING_HUMAN and never gate technical readiness; Gary's approval is not an obligation here.
An inspection that finds a defect opens an actionable v2 defect (`open_defects_from_inspection`) so the mission schedules a repair; a CLEAN inspection of the repaired candidate covers the appearance obligation and closes inspection-found defects.

Declaration: avatar-projects/<product>/coverage.json {"obligations": [{"item", "kind", "views"?}], "require_build": bool (default true), "runtime": [names]} PLUS obligations derived from the product's own declarations
(contracts/components/<product>/ship-toggles.json toggles -> (toggle:<id>, toggle)); per-part appearance obligations are declared where a part has captures worth inspecting.  Pure Python, avatar-agnostic."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tools.phase import evidence_binding as EB

SCHEMA = "af-coverage-evidence/1"
STORE = "contracts/pipeline/coverage-evidence.jsonl"
KINDS = ("appearance", "deformation", "materials", "toggle", "rig_movement", "export_budget", "build")
DEFAULT_VIEWS = ("front", "side", "back", "threeq")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _jload(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def obligations(repo, product):
    """The declared obligation list of a product, derived (never typed into a checklist for one avatar)."""
    repo = Path(repo)
    decl = _jload(repo / "avatar-projects" / product / "coverage.json") or {}
    out, seen = [], set()

    def add(item, kind, **needs):
        oid = "%s|%s" % (item, kind)
        if oid not in seen:
            seen.add(oid)
            out.append({"id": oid, "item": item, "kind": kind, "needs": needs})
    for o in decl.get("obligations") or []:
        add(o["item"], o["kind"], **{k: v for k, v in o.items() if k not in ("item", "kind")})
    from factory.motion.leg_direction import derived_obligations
    for o in derived_obligations(decl.get("components")):
        # An explicit declaration may add sampling/profile requirements but cannot
        # turn a declared leg chain back into a scalar-angle/garment-only check.
        old = next((x for x in out if x["id"] == o["id"]), None)
        if old is None:
            add(o["item"], o["kind"], **o["needs"])
        else:
            old["needs"].update(o["needs"])
    tog = _jload(repo / "contracts" / "components" / product / "ship-toggles.json") or {}
    not_applicable = []
    for tid, pieces in sorted((tog.get("toggles") or {}).items()):
        if isinstance(pieces, (list, dict)) and not pieces:      # the contract itself declares the toggle has no geometry (lord-z rear_panel): nothing can be measured, and nothing is owed.  A toggle that DECLARES pieces stays an obligation even when its geometry is missing.
            not_applicable.append({"id": "toggle:%s|toggle" % tid, "item": "toggle:%s" % tid, "kind": "toggle", "why": "the toggle contract declares no geometry for %s" % tid})
            continue
        add("toggle:%s" % tid, "toggle")
    decl = dict(decl)
    decl["not_applicable"] = not_applicable
    if decl.get("require_build", True) and (repo / "avatar-projects" / product / "ship").is_dir():
        add("build", "build")
    return out, decl


def chain_required(repo, product):
    """The candidate->export->import->capture relationship is verified unless the product explicitly declares otherwise ("capture_chain": "off": only for fixtures with no exported build)."""
    return (_jload(Path(repo) / "avatar-projects" / product / "coverage.json") or {}).get("capture_chain", "required") != "off"


def runtime_items(repo, product):
    return list((_jload(Path(repo) / "avatar-projects" / product / "coverage.json") or {}).get("runtime") or [])


def rows(repo, product):
    p = Path(repo) / STORE
    out = []
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("schema") == SCHEMA and r.get("product") == product:
                out.append(r)
    return out


def record(repo, row):
    """Append one coverage-evidence row (append-only).  The reader re-verifies it against the files and the candidate, so a row is a claim, not coverage."""
    for k in ("product", "candidate_sha256", "obligation", "evidence"):
        if not row.get(k):
            raise ValueError("coverage row requires %s" % k)
    p = Path(repo) / STORE
    p.parent.mkdir(parents=True, exist_ok=True)
    n = len(p.read_text(encoding="utf-8").splitlines()) if p.is_file() else 0
    out = {**row, "schema": SCHEMA, "id": "cv-%04d" % (n + 1)}
    if "declaration" not in out:
        out["declaration"] = declaration_versions(repo, row["product"], row["obligation"])
    if str(row["obligation"]).startswith("leg_direction:") and not row.get("inherits_from"):
        # admission: evidence measured under a profile that is not QUALIFIED is kept as a diagnostic and can never become completion evidence, even if the profile is qualified later (re-measure then)
        ob = next((o for o in obligations(repo, row["product"])[0] if o["id"] == row["obligation"]), None)
        from factory.motion.leg_evidence import profile_admission
        out["admitted_as"], out["admission_why"] = profile_admission(repo, ob) if ob else ("DIAGNOSTIC", "profile NOT_QUALIFIED: the obligation is not declared")
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(out, sort_keys=True) + "\n")
    return out


def _file_ok(repo, ref):
    if not isinstance(ref, dict) or not ref.get("path") or not ref.get("sha256"):
        return None
    p = Path(ref["path"])
    p = p if p.is_absolute() else Path(repo) / p
    return p if p.is_file() and _sha(p) == ref["sha256"] else None


def finding_resolves_to(repo, doc, finding):
    """The defect id a CONFIRMED finding belongs to: the named defect its (item, region) maps to in coverage.json `known_defects`, else its stable inspection identity."""
    prod = doc.get("product") or ""
    item = (doc.get("obligation") or "|").split("|")[0]
    known = {"%s|%s" % (_slug(k.split("|")[0]), _slug(k.split("|")[1])): v for k, v in ((_jload(Path(repo) / "avatar-projects" / prod / "coverage.json") or {}).get("known_defects") or {}).items() if "|" in k}
    rid = _slug(finding.get("region_id") or finding.get("region"))
    return known.get("%s|%s" % (_slug(item), rid)) or defect_identity(prod, item, rid, finding.get("issue_class"))


def named_defects(repo, product):
    return set(((_jload(Path(repo) / "avatar-projects" / product / "coverage.json") or {}).get("known_defects") or {}).values())


def view_passes_for(repo, doc, view, defect_id):
    """A view satisfies the requirement of ONE defect when it is CLEAN, or when it is a DEFECT view whose confirmed findings ALL belong to OTHER NAMED defects (separately tracked, attributed through coverage.json known_defects) and the defect asked
    about is itself a named one.  An unattributed finding (no named defect) blocks every defect: it is not known to be someone else's.  INCONCLUSIVE never passes."""
    if view.get("verdict") == "CLEAN":
        return True
    if view.get("verdict") != "DEFECT" or not defect_id:
        return False
    named = named_defects(repo, doc.get("product") or "")
    if defect_id not in named:
        return False
    for f in view.get("findings") or []:
        if f.get("category") != "CONFIRMED_DEFECT":
            continue
        target = finding_resolves_to(repo, doc, f)
        if target == defect_id or target not in named:
            return False
    return True


def verify_inspection(repo, doc, candidate_sha256, required_views, defect_id=None, verdict_views=None, configuration_sha256=None):
    """(ok, problems): the document is an inspection of THIS candidate that examined every required view with the exact images (hash-checked) and found them clean (for `defect_id`: clean OF THAT DEFECT)."""
    problems = []
    if doc.get("schema") != "af-inspection/1":
        return False, ["not an af-inspection/1 document"]
    if doc.get("candidate_sha256") != candidate_sha256:
        problems.append("inspection is bound to another candidate")
    run = _file_ok(repo, doc.get("capture_run"))
    if run is None:
        problems.append("capture run record missing or changed")
    else:
        rec = _jload(run) or {}
        if rec.get("candidate_sha256") != candidate_sha256:
            problems.append("the capture run is of another candidate")
        if chain_required(repo, doc.get("product") or ""):
            from factory.avatar import capture_chain as CC
            problems.extend("capture chain: %s" % x for x in CC.verify(repo, rec, candidate_sha256, configuration_sha256)[1])
        shown = {i.get("sha256") for i in rec.get("images") or []}
    views = {v.get("view"): v for v in doc.get("views") or [] if isinstance(v, dict)}
    for need in required_views:
        v = views.get(need)
        if v is None:
            problems.append("required view %r was not examined" % need)
            continue
        img = _file_ok(repo, v.get("image"))
        if img is None:
            problems.append("view %r: image missing or changed" % need)
        elif run is not None and v["image"]["sha256"] not in shown:
            problems.append("view %r: the image is not in the capture run" % need)
        if not str(v.get("notes", "")).strip():
            problems.append("view %r: no observation recorded" % need)
        if (verdict_views is None or need in verdict_views) and not view_passes_for(repo, doc, v, defect_id):          # every examined view must be sound evidence; only the views the requirement names must also pass
            problems.append("view %r: verdict %s" % (need, v.get("verdict")))
    if not (doc.get("worker") or {}).get("kind"):
        problems.append("the inspecting worker is not identified")
    return (not problems), problems


def _verified(repo, row, ob, candidate_sha256, configuration_sha256=None, configuration=None, all_rows=None, _depth=0):
    if row.get("candidate_sha256") != candidate_sha256 or row.get("obligation") != ob["id"]:
        return False, "row is for another candidate or obligation"
    if row.get("inherits_from"):
        return _verified_inherited(repo, row, ob, candidate_sha256, configuration, all_rows, _depth)
    ref = row["evidence"]
    f = _file_ok(repo, ref)
    if f is None:
        return False, "evidence file missing or changed"
    kind = ob["kind"]
    doc = _jload(f) or {}
    if kind == "appearance":
        ok, probs = verify_inspection(repo, doc, candidate_sha256, ob["needs"].get("views") or list(DEFAULT_VIEWS), configuration_sha256=configuration_sha256)
        if not ok:
            return False, ("inspection not clean/complete: " + "; ".join(probs)[:300] if probs else "inspection not clean/complete")
    elif kind == "build":
        if not (doc.get("result") == "PASS" and ((doc.get("provenance_binding") or {}).get("candidate_blend") or {}).get("sha256") == candidate_sha256):
            return False, "Build & Test report is not a PASS bound to this candidate"
    elif ob["needs"].get("validator") == "arm_review/1":
        from factory.motion import arm_coverage as AC
        problems = AC.verify_review(repo, _builds_root(repo), ref, candidate_sha256, ob["needs"].get("contract"))
        if problems:
            return False, "whole-arm review: " + "; ".join(problems)
    else:
        problems = EB.bind(repo, ref["path"], ref["sha256"], ob["id"], candidate_sha256)
        if problems:
            return False, "; ".join(problems)
        if ob["needs"].get("validator") == "arm_review/1":
            pass                                           # handled below: the evidence is a vr-motion review, not an af-evidence measurement
        elif ob["needs"].get("validator") == "leg_direction/2":
            if row.get("admitted_as") == "DIAGNOSTIC":
                return False, "leg direction UNVERIFIED: admitted as a diagnostic (%s)" % row.get("admission_why")
            if configuration is None:
                return False, "leg direction UNVERIFIED: current Unity configuration is unavailable"
            from factory.motion.leg_evidence import validate
            problems = validate(repo, doc, ob, candidate_sha256)
            if problems:
                return False, "; ".join(problems)
    if configuration is not None:
        probs = configuration_problems(repo, row, ob, doc, configuration)
        if probs:
            return False, "; ".join(probs)
    return True, ""


def _builds_root(repo):
    """The runtime builds tree a review's 'builds/...' paths resolve against: the checkout's own when it has one, else the canonical main checkout's (CLAUDE.md: one runtime builds tree)."""
    own = Path(repo) / "builds"
    if own.is_dir():
        return own
    try:
        from tools.phase import ship_finish_chain as SC
        return Path(SC.CANONICAL) / "builds"
    except Exception:
        return own


def _decisive_failure(repo, row, ob, candidate_sha256):
    """A validly bound result of THIS candidate for this obligation that is not a pass (a FAIL measurement, a DEFECT inspection, a failed build).  It decides: an older PASS behind it is not coverage."""
    if row.get("candidate_sha256") != candidate_sha256 or row.get("obligation") != ob["id"] or row.get("inherits_from"):
        return None
    f = _file_ok(repo, row.get("evidence"))
    doc = _jload(f) if f is not None else None
    if not isinstance(doc, dict):
        return None
    if ob["kind"] == "appearance":
        if doc.get("schema") == "af-inspection/1" and doc.get("candidate_sha256") == candidate_sha256:
            bad = [v.get("view") for v in doc.get("views") or [] if isinstance(v, dict) and v.get("verdict") == "DEFECT"]
            return ("a later inspection of this candidate found a defect in view(s) %s" % ", ".join(map(str, bad))) if bad else None
        return None
    if ob["needs"].get("validator") == "arm_review/1":
        from factory.motion import arm_coverage as AC
        if ((doc.get("identity") or {}).get("blend") or {}).get("sha256") == candidate_sha256:
            st = AC.assess(doc.get("rows") or [], AC.load(repo, ob["needs"].get("contract")))
            return ("a later whole-arm review of this candidate FAILED: %s" % ", ".join("%s %s" % (f["motion_id"], f["side"]) for f in st["failed"][:6])) if st["state"] == "FAIL" else None
        return None
    if ob["kind"] == "build":
        if ((doc.get("provenance_binding") or {}).get("candidate_blend") or {}).get("sha256") == candidate_sha256 and doc.get("result") not in (None, "PASS"):
            return "a later Build & Test of this candidate is %s" % doc.get("result")
        return None
    if doc.get("schema") == EB.SCHEMA and (doc.get("subject") or {}).get("candidate_sha256") == candidate_sha256:
        v = ((doc.get("covers") or {}).get(ob["id"]) or {}).get("verdict")
        if v in ("FAIL", "FAILED", "DEFECT"):
            return "a later measurement of this candidate is %s" % v
    return None


def status(repo, product, candidate_sha256, configuration_sha256=None, configuration=None):
    """{obligations, covered[], unverified[{id, why}], waiting_human[], not_applicable[], inherited{}}.  Each obligation needs ITS OWN evidence on THIS candidate -- and, when the
    caller names the candidate's Unity configuration, on THIS configuration: the same blend imported with a different Avatar reference/skeleton is a different thing to inspect (z3z vs z4a, 2026-11-03).
    `configuration_sha256` is the older single hash (appearance inspections only).  `configuration` ({assembly_sha256, classes{}}, factory.avatar.capture_chain.assembly_identity) binds EVERY kind of
    Unity-derived evidence to the Unity assets that obligation actually depends on.
    The NEWEST validly bound result decides: a later FAIL of this candidate is never hidden by an older PASS, and a row named in another row's `supersedes` never counts."""
    obs, decl = obligations(repo, product)
    all_rows = rows(repo, product)
    gone = {x for r in all_rows for x in (r.get("supersedes") or [])}
    by = {}
    for r in all_rows:
        if r.get("id") not in gone:
            by.setdefault(r["obligation"], []).append(r)
    covered, unverified, inherited = [], [], {}
    for ob in obs:
        why = None
        ok = False
        for r in reversed(by.get(ob["id"], [])):
            ok, w = _verified(repo, r, ob, candidate_sha256, configuration_sha256, configuration, all_rows)
            if ok:
                if r.get("inherits_from"):
                    inherited[ob["id"]] = {"row": r.get("id"), "from_candidate": r["inherits_from"].get("candidate_sha256"), "from_row": r["inherits_from"].get("row")}
                break
            if r.get("candidate_sha256") == candidate_sha256 and why is None:
                why = w                                           # the reason shown is the NEWEST record of this candidate, not whatever an old row said
            if ob["needs"].get("validator") == "leg_direction/2" and r.get("candidate_sha256") == candidate_sha256:
                break  # invalid/missing newer leg evidence cannot revive an older PASS
            fail = _decisive_failure(repo, r, ob, candidate_sha256)
            if fail:
                why = fail
                break
        if not ok and why is None:
            why = "no evidence recorded" if not by.get(ob["id"]) else "row is for another candidate or obligation"
            if ob["needs"].get("validator") == "leg_direction/2":
                why = "leg direction UNVERIFIED: independent profile and bound bone-motion evidence required; clothing scores and scalar knee angles are insufficient"
        (covered if ok else unverified).append(ob["id"] if ok else {"id": ob["id"], "item": ob["item"], "kind": ob["kind"], "why": why})
    return {"obligations": [o["id"] for o in obs], "covered": covered, "unverified": unverified, "waiting_human": runtime_items(repo, product), "not_applicable": decl.get("not_applicable") or [],
            "inherited": inherited}


def _slug(x):
    import re
    return re.sub(r"[^a-z0-9]+", "-", str(x or "").lower()).strip("-") or "unspecified"


def defect_identity(product, item, region_id, issue_class):
    """A STABLE defect id for what was seen, independent of the worker's wording: the same region and issue class on the same item is the same defect across views, runs and candidates."""
    return "insp-" + hashlib.sha256(("%s|%s|%s|%s" % (product, item, _slug(region_id), _slug(issue_class))).encode()).hexdigest()[:10]


def open_defects_from_inspection(repo, doc, owner="Lead"):
    """Every CONFIRMED_DEFECT finding of an inspection becomes (or joins) a v2 defect (technical, actionable) with a stable identity.  Hypotheses, intended-design details and capture failures never do.
    A finding that matches a defect already recorded for the product (same stable id) is not opened again: a view it was newly seen in is added to that defect's requirement (a superset amendment).  A finding
    mapped in coverage.json `known_defects` ("<item>|<region_id>") joins the named existing defect instead.  Returns {opened[], joined[], existing[]}."""
    from factory.avatar import defect_inventory as DI
    from tools.phase import repair_cycle as RC
    prod, cand = doc["product"], doc["candidate_sha256"]
    item = (doc.get("obligation") or "item|appearance").split("|")[0]
    known = {"%s|%s" % (_slug(k.split("|")[0]), _slug(k.split("|")[1])): v for k, v in ((_jload(Path(repo) / "avatar-projects" / prod / "coverage.json") or {}).get("known_defects") or {}).items() if "|" in k}
    inv = {d["defect_id"]: d for d in DI.inventory(repo, prod, doc["lineage"])["defects"] if d["status"] != "withdrawn"}
    out = {"opened": [], "joined": [], "existing": []}
    for v in doc.get("views") or []:
        for fnd in v.get("findings") or []:
            if fnd.get("category", "CONFIRMED_DEFECT") != "CONFIRMED_DEFECT" or v.get("verdict") != "DEFECT":
                continue
            rid = _slug(fnd.get("region_id") or fnd.get("region") or v.get("view"))
            if "%s|%s" % (_slug(item), rid) in known:
                out["joined"].append({"defect_id": known["%s|%s" % (_slug(item), rid)], "view": v["view"], "symptom": fnd.get("symptom")})
                continue
            did = defect_identity(prod, item, rid, fnd.get("issue_class"))
            img = v["image"]
            ref = {"path": img["path"], "sha256": img["sha256"]}
            have = inv.get(did)
            views = [v.get("view")]
            if have is not None:
                hv = list((have.get("closure_criterion") or {}).get("views") or [])
                if v.get("view") in hv:
                    out["existing"].append(did)
                    continue
                views = hv + [v.get("view")]
            crit = {"text": "a later inspection of the repaired candidate shows no such defect in the %s view(s) (same capture views)" % ", ".join(views), "inspection": True, "requires_visual_review": True, "views": views, "obligation": doc.get("obligation")}
            RC.append_event({"event": "open", "defect_id": did, "product": prod, "lineage": doc["lineage"], "component": item, "candidate_sha256": cand,
                             "region": fnd.get("region") or rid, "symptom": fnd.get("symptom", "defect found on inspection"), "kind": "technical", "measured": {"found_by": (doc.get("worker") or {}).get("kind", "inspection"), "issue_class": fnd.get("issue_class") or "other"},
                             "hypotheses": [], "owner": owner, "dependencies": [], "authority": {"scope": "inspection finding of the finish mission", "citation": "af-inspection %s" % doc.get("run_id", "")},
                             "closure_criterion": crit, "reference_views": (have.get("reference_views") if have else None) or [ref], "candidate_views": ((have.get("candidate_views") if have else None) or []) + [ref]}, repo=repo)
            (out["opened"] if have is None else out["joined"]).append(did if have is None else {"defect_id": did, "view": v["view"]})
            inv[did] = inv.get(did) or {"defect_id": did, "closure_criterion": crit}
            inv[did]["closure_criterion"] = crit
    return out


# =========================================================================== per-part checklist, configuration binding and inheritance (audit 2026-11-05)
# Nothing below is a second completion store.  A product DECLARES its parts in coverage.json `components`; every state is DERIVED on each call from the coverage rows, the defect records, the candidate's
# own content (component snapshot) and its Unity assembly identity.
STATES = ("rest_appearance", "mechanics", "unity_integration", "runtime")
KIND_STATE = {"appearance": "rest_appearance", "materials": "rest_appearance", "deformation": "mechanics", "toggle": "mechanics", "rig_movement": "mechanics", "export_budget": "unity_integration",
              "build": "unity_integration"}
_ALL_TYPES = ("positions", "topology", "uv", "material_index", "normals", "shape_keys", "weights", "object", "materials", "rig")
KIND_TYPES = {"appearance": _ALL_TYPES, "materials": _ALL_TYPES, "build": _ALL_TYPES,
              "deformation": ("positions", "topology", "weights", "shape_keys", "rig", "object"),
              "rig_movement": ("positions", "topology", "weights", "shape_keys", "rig", "object"),
              "toggle": ("positions", "topology", "shape_keys", "material_index", "object"),
              "export_budget": ("topology", "material_index", "materials", "object")}
EQUIVALENCE_SCHEMA = "af-component-equivalence/1"


def components(repo, product):
    """The product's `components` declaration, or None."""
    comp = (_jload(Path(repo) / "avatar-projects" / product / "coverage.json") or {}).get("components")
    return comp if isinstance(comp, dict) and comp.get("parts") else None


def obligation_parts(comp, oid, with_dependencies=True):
    """The part ids an obligation is evidence for (and, by default, the parts those depend on).  '*' means every part."""
    if not comp:
        return []
    ids = [p["id"] for p in comp["parts"]]
    own = (comp.get("obligation_parts") or {}).get(oid, [])
    from factory.motion.leg_direction import derived_obligations
    leg = next((x for x in derived_obligations(comp) if x["id"] == oid), None)
    if leg:
        own = [leg["part"]]
    own = list(ids) if own == "*" else [x for x in own if x in ids]
    if not with_dependencies:
        return own
    out = list(own)
    by = {p["id"]: p for p in comp["parts"]}
    for cid in own:
        for dep in by[cid].get("depends_on") or []:
            if dep in by and dep not in out:
                out.append(dep)
    return out


def _h(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def declaration_versions(repo, product, oid):
    """{obligation_sha256, parts_sha256}: the version of the obligation's own declaration (views, regions, criterion) and of the source authority / selector of the parts it is evidence for.
    Stamped on a coverage row when it is recorded; inheritance requires both to be unchanged."""
    decl = _jload(Path(repo) / "avatar-projects" / product / "coverage.json") or {}
    item, _, kind = oid.partition("|")
    ob = next((o for o in decl.get("obligations") or [] if o.get("item") == item and o.get("kind") == kind), {"item": item, "kind": kind, "derived": True})
    from factory.motion.leg_direction import derived_obligations
    leg = next((x for x in derived_obligations(decl.get("components")) if x["id"] == oid), None)
    if leg:
        ob = {**ob, "leg_direction": leg}
    comp = decl.get("components") if isinstance(decl.get("components"), dict) else None
    by = {p["id"]: p for p in (comp or {}).get("parts") or []}
    parts = [{k: by[c].get(k) for k in ("id", "selector", "source", "depends_on")} for c in obligation_parts(comp, oid)] if comp else []
    return {"obligation_sha256": _h(ob), "parts_sha256": _h(parts)}


def needed_classes(repo, product, oid, configuration):
    """The Unity dependency classes an obligation's evidence rests on: those its parts declare (`unity`), or every class when the product declares no parts or the obligation covers the whole avatar."""
    comp = components(repo, product)
    every = sorted((configuration or {}).get("classes") or {})
    if oid.startswith("leg_direction:"):
        return every  # pose, reference, constraints and drivers are whole-assembly inputs
    if not comp:
        return every
    own = (comp.get("obligation_parts") or {}).get(oid)
    if own == "*" or own is None:
        return every
    by = {p["id"]: p for p in comp["parts"]}
    out = []
    for cid in obligation_parts(comp, oid):
        for c in by[cid].get("unity") or []:
            if c not in out:
                out.append(c)
    return out or every                                           # parts that declare no Unity class: the evidence rests on the whole assembly, never on nothing


def class_problems(recorded, current, needed):
    """Why evidence bound to `recorded` does not hold on `current` for the classes it needs ([] when it does).  A needed class that is absent from either side, or that could not be resolved, REFUSES:
    a dependency nobody could compare is not an unchanged dependency."""
    from factory.avatar.capture_chain import UNRESOLVED
    rec, cur = (recorded or {}).get("classes") or {}, (current or {}).get("classes") or {}
    out, changed = [], []
    for c in needed:
        missing = [w for w, side in (("not in the recorded binding", rec), ("not in the current assembly", cur)) if c not in side]
        if missing:
            out.append("required Unity dependency missing: %s (%s)" % (c, ", ".join(missing)))
        elif str(rec[c]).startswith(UNRESOLVED) or str(cur[c]).startswith(UNRESOLVED):
            out.append("required Unity dependency could not be resolved: %s" % c)
        elif rec[c] != cur[c]:
            changed.append(c)
    if changed:
        out.append("Unity dependency changed since the evidence was taken: %s" % ", ".join(changed))
    return out


def recorded_configuration(repo, row, ob, doc):
    """The Unity assembly identity the evidence says it was taken on: in the evidence document (`configuration`), in an inspection's capture run (`chain.configuration`), or on the row for a Build & Test report."""
    if isinstance(doc, dict) and isinstance(doc.get("configuration"), dict) and doc["configuration"].get("classes"):
        return doc["configuration"]
    if ob["kind"] == "appearance" and isinstance(doc, dict):
        run = _file_ok(repo, doc.get("capture_run"))
        rec = (_jload(run) or {}) if run is not None else {}
        conf = (rec.get("chain") or {}).get("configuration")
        if isinstance(conf, dict) and conf.get("classes"):
            return conf
    if isinstance(row.get("configuration"), dict) and row["configuration"].get("classes"):
        return row["configuration"]
    return None


def configuration_problems(repo, row, ob, doc, configuration):
    """Every kind of Unity-derived evidence is bound to the Unity assets it depends on.  Evidence that records no assembly identity was measured on an unknown configuration: it is not relabelled, it is re-measured."""
    rec = recorded_configuration(repo, row, ob, doc)
    if rec is None:
        return ["measured, configuration unbound: the evidence does not record the Unity assembly it was taken on"]
    if rec.get("class_identity_version") != configuration.get("class_identity_version"):
        return ["measured under another definition of the Unity dependency classes (version %s, now %s): the evidence is re-measured, not converted" % (rec.get("class_identity_version"), configuration.get("class_identity_version"))]
    needed = needed_classes(repo, row["product"], ob["id"], configuration)
    if set(needed) == set(configuration.get("classes") or {}):   # evidence that rests on the whole assembly also rests on every class it was recorded with
        needed = sorted(set(needed) | set(rec.get("classes") or {}))
    return class_problems(rec, configuration, needed)


# --------------------------------------------------------------------------- equivalence of two candidates, part by part (recomputed, cached by snapshot identity)
def _snapshot_base(repo, sha):
    return Path(repo) / "builds" / "_avatar" / "_component-snapshots" / sha


def equivalence(repo, product, parent_sha, child_sha):
    """(comparison, problems): tools/phase/component_digest.compare of the two candidates' cached snapshots under the parent's pinned membership.  Recomputed from the snapshot files (never from a record of a
    past comparison); the result is cached beside them keyed by both snapshot identities."""
    from tools.phase import component_digest as CD
    from tools.phase import component_membership as CM
    a, b = _snapshot_base(repo, parent_sha), _snapshot_base(repo, child_sha)
    for base, sha in ((a, parent_sha), (b, child_sha)):
        if not (base.with_suffix(".json").is_file() and base.with_suffix(".npz").is_file()):
            return None, ["no component snapshot of candidate %s (take one with tools/phase/component_snapshot.py)" % sha[:12]]
    ident = {"parent": CD.file_identity(a), "child": CD.file_identity(b)}
    cache = a.parent / ("compare-%s-%s.json" % (parent_sha[:16], child_sha[:16]))
    got = _jload(cache) if cache.is_file() else None
    if isinstance(got, dict) and got.get("identity") == ident:
        return got["comparison"], []
    sa, sb = CD.load(a), CD.load(b)
    if (sa.get("blend") or {}).get("sha256") != parent_sha or (sb.get("blend") or {}).get("sha256") != child_sha:
        return None, ["a cached snapshot is not of the candidate it is filed under"]
    pin = CM.for_snapshot(repo, product, sa)
    if pin is None:
        return None, ["candidate %s has no pinned component membership" % parent_sha[:12]]
    try:
        cmp_ = CD.compare(sa, sb, pin)
    except CD.AmbiguousMapping as exc:
        return None, ["the two candidates cannot be put in correspondence: %s" % exc]
    try:
        cache.write_text(json.dumps({"identity": ident, "comparison": cmp_}), encoding="utf-8")
    except OSError:
        pass
    return cmp_, []


def equivalence_problems(repo, product, ob, parent_sha, child_sha):
    """Why evidence for `ob` on the parent does NOT carry to the child ([] when every part it depends on is identical in every data type that kind of evidence rests on)."""
    comp = components(repo, product)
    if not comp:
        return ["the product declares no components, so nothing can be shown unchanged"]
    parts = obligation_parts(comp, ob["id"])
    if not parts:
        return ["no part is declared for this obligation"]
    cmp_, probs = equivalence(repo, product, parent_sha, child_sha)
    if probs:
        return probs
    out = []
    for cid in parts:
        per = cmp_["components"].get(cid)
        if per is None:
            out.append("part %s is not in the parent's membership" % cid)
            continue
        types = KIND_TYPES.get(ob["kind"], _ALL_TYPES)
        if (ob.get("needs") or {}).get("pose") == "rest":         # a check of the REST form does not depend on how the part is weighted or rigged: a weights-only repair keeps the rest-form asset
            types = tuple(t for t in types if t not in ("weights", "rig"))
        diff = [t for t in types if not per[t]["identical"]]
        if diff:
            out.append("%s changed (%s)" % (cid, ", ".join(diff)))
    if cmp_.get("objects_added") or cmp_.get("objects_removed"):
        out.append("objects were added or removed")
    return out


def _verified_inherited(repo, row, ob, candidate_sha256, configuration, all_rows, depth):
    """A row that covers an obligation on a successor BY PROOF that the parts it depends on are unchanged.  Everything is re-verified now: the parent row against its own candidate (and against the CURRENT
    Unity dependencies), the proof file, the recomputed part comparison, and the declaration versions."""
    if depth > 8:
        return False, "inheritance chain too long"
    inh = row["inherits_from"]
    parent_sha = inh.get("candidate_sha256")
    all_rows = all_rows if all_rows is not None else rows(repo, row["product"])
    parent = next((r for r in all_rows if r.get("id") == inh.get("row")), None)
    if parent is None or parent.get("obligation") != ob["id"] or parent.get("candidate_sha256") != parent_sha:
        return False, "inherited from a row that does not exist for this obligation"
    if ob["needs"].get("validator") == "leg_direction/2":
        gone = {x for r in all_rows for x in (r.get("supersedes") or [])}
        latest = next((r for r in reversed(all_rows) if r.get("candidate_sha256") == parent_sha and r.get("obligation") == ob["id"] and r.get("id") not in gone), None)
        if latest is None or latest.get("id") != parent.get("id"):
            return False, "inherited leg evidence is superseded or is not the parent's latest result"
    f = _file_ok(repo, row.get("evidence"))
    proof = _jload(f) if f is not None else None
    if not isinstance(proof, dict) or proof.get("schema") != EQUIVALENCE_SCHEMA:
        return False, "equivalence proof missing or changed"
    if (proof.get("parent") or {}).get("candidate_sha256") != parent_sha or (proof.get("child") or {}).get("candidate_sha256") != candidate_sha256 or proof.get("obligation") != ob["id"]:
        return False, "the equivalence proof is for another pair of candidates or another obligation"
    ok, why = _verified(repo, parent, ob, parent_sha, None, configuration, all_rows, depth + 1)
    if not ok:
        return False, "the inherited evidence is not valid on its own candidate: %s" % why
    now = declaration_versions(repo, row["product"], ob["id"])
    was = parent.get("declaration")
    if not isinstance(was, dict):
        return False, "the inherited evidence does not record the criterion / view / source-authority version it was made under"
    if was.get("obligation_sha256") != now["obligation_sha256"]:
        return False, "the obligation criterion or required views changed since the evidence was made"
    if was.get("parts_sha256") != now["parts_sha256"]:
        return False, "the source authority or membership declaration of its parts changed since the evidence was made"
    probs = equivalence_problems(repo, row["product"], ob, parent_sha, candidate_sha256)
    if probs:
        return False, "not unchanged since %s: %s" % (parent_sha[:12], "; ".join(probs)[:300])
    return True, ""


def carry_forward(repo, product, parent_sha, child_sha, out_dir, configuration=None, record_rows=True):
    """Record inheritance rows for every obligation that is covered on the parent AND whose parts are proven unchanged on the child.  Returns {inherited[], not_inherited[{id, why}]}.
    Nothing is relabelled: the parent rows stay as they are; each new row names its parent row and a proof document, and the reader re-verifies all of it on every read.
    `record_rows=False` computes the same answer and writes NOTHING (no proof, no row): for showing what would carry to a file that is not, or not yet, a candidate."""
    obs, _ = obligations(repo, product)
    all_rows = rows(repo, product)
    gone = {x for r in all_rows for x in (r.get("supersedes") or [])}
    out = {"inherited": [], "not_inherited": []}
    out_dir = Path(out_dir)
    for ob in obs:
        parent = None
        why = "not covered on the parent"
        for r in reversed([r for r in all_rows if r.get("obligation") == ob["id"] and r.get("id") not in gone]):
            ok, why = _verified(repo, r, ob, parent_sha, None, configuration, all_rows)
            if ok:
                parent = r
                break
            if ob["needs"].get("validator") == "leg_direction/2" and r.get("candidate_sha256") == parent_sha:
                break
            if _decisive_failure(repo, r, ob, parent_sha):
                break
        if parent is None:
            out["not_inherited"].append({"id": ob["id"], "why": "parent: %s" % why})
            continue
        if not isinstance(parent.get("declaration"), dict):
            out["not_inherited"].append({"id": ob["id"], "why": "the parent evidence does not record its declaration version"})
            continue
        probs = equivalence_problems(repo, product, ob, parent_sha, child_sha)
        if probs:
            out["not_inherited"].append({"id": ob["id"], "why": "; ".join(probs)[:300]})
            continue
        if not record_rows:
            out["inherited"].append({"id": ob["id"], "row": None, "from_row": parent["id"]})
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        proof = {"schema": EQUIVALENCE_SCHEMA, "product": product, "obligation": ob["id"], "parent": {"candidate_sha256": parent_sha, "row": parent["id"]}, "child": {"candidate_sha256": child_sha},
                 "parts": obligation_parts(components(repo, product), ob["id"]), "data_types": list(KIND_TYPES.get(ob["kind"], _ALL_TYPES)), "declaration": declaration_versions(repo, product, ob["id"])}
        pf = out_dir / ("equivalence-%s-%s.json" % (_slug(ob["id"]), child_sha[:12]))
        pf.write_text(json.dumps(proof, indent=1), encoding="utf-8")
        try:
            rel = str(pf.resolve().relative_to(Path(repo).resolve())).replace("\\", "/")
        except ValueError:
            rel = str(pf).replace("\\", "/")
        row = record(repo, {"product": product, "candidate_sha256": child_sha, "obligation": ob["id"], "evidence": {"path": rel, "sha256": _sha(pf)}, "tool": "factory.avatar.coverage:carry_forward",
                            "inherits_from": {"candidate_sha256": parent_sha, "row": parent["id"]}, "declaration": parent["declaration"]})
        out["inherited"].append({"id": ob["id"], "row": row["id"], "from_row": parent["id"]})
    return out


# --------------------------------------------------------------------------- the derived per-part checklist
def _defect_parts(comp, defect):
    ids = [p["id"] for p in comp["parts"]]
    explicit = [p["id"] for p in comp["parts"] if defect.get("defect_id") in (p.get("defect_ids") or [])]
    if explicit:
        return explicit
    c = str(defect.get("component") or "")
    for row in comp.get("cross_part") or []:                      # a finding of a whole-avatar / multi-part inspection is listed once, on its own row, not charged to every part
        if c in (row.get("defect_components") or []):
            return [row["id"]]
    mapped = (comp.get("defect_component_parts") or {}).get(c)
    if mapped is not None:
        return list(ids) if mapped == "*" else [x for x in mapped if x in ids]
    return [p["id"] for p in comp["parts"] if any(c == d or c.startswith(d + " ") or c.startswith(d + "-") or c.startswith(d + "(") for d in (p.get("defect_components") or []))]


def _defect_state(comp, defect):
    declared = (comp.get("defect_states") or {}).get(defect.get("defect_id"))
    if declared in STATES:
        return declared
    crit = defect.get("closure_criterion") or {}
    return "rest_appearance" if str(defect.get("defect_id", "")).startswith("insp-") or (crit.get("inspection") and not crit.get("metric")) else "mechanics"


def component_status(repo, product, candidate_sha256, cov=None, finish=None, configuration=None):
    """The per-part checklist of one exact candidate, DERIVED: [{id, label, source, fingerprint, states{rest_appearance, mechanics, unity_integration, runtime}, gary_verdicts[], open_defects[], depends_on[],
    next_action}].  Each state is {state, evidence[], inherited[], missing[{id, why}], defects[], reason}:
      VERIFIED        every declared check of that kind is covered on this candidate and no technical defect is open against it
      INHERITED       as VERIFIED, with at least one check carried from a predecessor by a re-verified proof that the part is unchanged
      UNVERIFIED      a declared check has no valid evidence (the reason says which and why)
      FAILED          the newest bound result of a declared check is a failure
      OPEN_DEFECT     a technical defect is open against the part (a covered check never hides it)
      BLOCKED         the only thing open is a recorded disposition waiting on a person
      NOT_DECLARED    no check of that kind is declared for the part (so nothing is claimed)
    Engineering states, Gary's visual verdicts and runtime verification are separate: a verdict is listed under gary_verdicts, runtime is always WAITING_HUMAN here.  A closed defect completes nothing by itself."""
    comp = components(repo, product)
    if not comp:
        return None
    cov = cov if cov is not None else status(repo, product, candidate_sha256, configuration=configuration)
    obs, _ = obligations(repo, product)
    kind_of = {o["id"]: o["kind"] for o in obs}
    unver = {u["id"]: u["why"] for u in cov["unverified"]}
    inherited = cov.get("inherited") or {}
    tech = list((finish or {}).get("technical_open") or [])
    aesthetic = list((finish or {}).get("aesthetic_choices") or [])
    actions = list((finish or {}).get("next_actions") or [])
    fingerprints = {}
    try:
        from tools.phase import component_digest as CD
        from tools.phase import component_membership as CM
        base = _snapshot_base(repo, candidate_sha256)
        if base.with_suffix(".npz").is_file():
            snap = CD.load(base)
            pin = CM.for_snapshot(repo, product, snap)
            if pin is not None:
                fingerprints = CD.digest(snap, pin)["components"]
    except Exception:                                              # the checklist never fails because a fingerprint could not be shown
        fingerprints = {}
    out = []
    cross = list(comp.get("cross_part") or [])
    claimed = {o for row in cross for o in (row.get("obligations") or [])}
    shared = [oid for oid in kind_of if (comp.get("obligation_parts") or {}).get(oid) == "*" and kind_of[oid] in ("build", "export_budget")]
    for part in list(comp["parts"]) + cross:
        cid = part["id"]
        if part in cross:
            mine = [o for o in (part.get("obligations") or []) if o in kind_of]
        else:
            mine = [oid for oid in kind_of if oid not in claimed and (comp.get("obligation_parts") or {}).get(oid) != "*" and cid in obligation_parts(comp, oid, with_dependencies=False)] + shared
        defects = [d for d in tech if cid in _defect_parts(comp, d)]
        states = {}
        for st in STATES[:3]:
            oids = [o for o in mine if KIND_STATE.get(kind_of[o]) == st]
            ds = [d for d in defects if _defect_state(comp, d) == st]
            missing = [{"id": o, "why": unver[o]} for o in oids if o in unver]
            failed = [m for m in missing if m["why"].startswith("a later ")]
            waiting = [d for d in ds if d.get("status") in ("blocked", "needs_gary", "accepted-limitation")]
            working = [d for d in ds if d not in waiting]
            if failed:
                state, reason = "FAILED", "; ".join("%s: %s" % (m["id"], m["why"]) for m in failed)
            elif working:
                state, reason = "OPEN_DEFECT", "; ".join("%s (%s)" % (d["defect_id"], d["status"]) for d in working)
            elif missing:
                state, reason = "UNVERIFIED", "; ".join("%s: %s" % (m["id"], m["why"]) for m in missing)[:600]
            elif waiting:
                state, reason = "BLOCKED", "; ".join("%s (%s)" % (d["defect_id"], d["status"]) for d in waiting)
            elif not oids:
                state, reason = "NOT_DECLARED", "no %s check is declared for this part" % st.replace("_", " ")
            elif any(o in inherited for o in oids):
                state, reason = "INHERITED", "unchanged since %s (re-verified proof)" % ", ".join(sorted({inherited[o]["from_candidate"][:12] for o in oids if o in inherited}))
            else:
                state, reason = "VERIFIED", "every declared check is covered on this candidate"
            states[st] = {"state": state, "reason": reason, "evidence": [o for o in oids if o not in unver and o not in inherited], "inherited": [o for o in oids if o in inherited], "missing": missing,
                          "defects": [d["defect_id"] for d in ds]}
        states["runtime"] = {"state": "WAITING_HUMAN", "reason": "client / headset behaviour is never established here; it needs the exact-candidate human-test gate", "evidence": [], "inherited": [], "missing": [], "defects": []}
        nxt = next((a for a in actions if (a.get("defect_id") and any(a["defect_id"] == d["defect_id"] for d in defects)) or (a.get("obligation") in mine)), None)
        out.append({"id": cid, "label": part.get("label") or cid, "source": part.get("source"), "depends_on": list(part.get("depends_on") or []),
                    "fingerprint": ({t: fingerprints[cid][t][:12] for t in _ALL_TYPES} if cid in fingerprints else None), "vertices": (fingerprints.get(cid) or {}).get("vertices"),
                    "states": states, "gary_verdicts": [{"defect_id": d["defect_id"], "status": d.get("status")} for d in aesthetic if cid in _defect_parts(comp, d)],
                    "open_defects": [{"defect_id": d["defect_id"], "status": d["status"], "state": _defect_state(comp, d)} for d in defects],
                    "next_action": ({k: nxt.get(k) for k in ("action", "defect_id", "obligation", "owner")} if nxt else None)})
    return out


def checklist_text(parts):
    """The derived checklist as a plain table (one row per part): rest appearance | mechanics | Unity integration | runtime | open defects | next."""
    short = {"VERIFIED": "verified", "INHERITED": "inherited", "UNVERIFIED": "unverified", "FAILED": "FAILED", "OPEN_DEFECT": "open defect", "BLOCKED": "blocked", "NOT_DECLARED": "-", "WAITING_HUMAN": "waiting"}
    rows = [("part", "rest appearance", "mechanics", "Unity integration", "runtime", "open defects", "next")]
    for c in parts or []:
        st = c["states"]
        nxt = c.get("next_action") or {}
        rows.append((c["id"], short[st["rest_appearance"]["state"]], short[st["mechanics"]["state"]], short[st["unity_integration"]["state"]], short[st["runtime"]["state"]],
                     ", ".join(d["defect_id"] for d in c["open_defects"][:3]) + (" +%d" % (len(c["open_defects"]) - 3) if len(c["open_defects"]) > 3 else ""),
                     ("%s %s" % (nxt.get("action") or "", nxt.get("defect_id") or nxt.get("obligation") or "")).strip()))
    w = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(str(x).ljust(w[i]) for i, x in enumerate(r)).rstrip() for r in rows)


if __name__ == "__main__":                                        # python -m factory.avatar.coverage <product> <tag>   (read-only: prints the derived per-part checklist of that ship candidate)
    import sys as _sys
    from factory.avatar import finish as _FIN
    _repo = Path(__file__).resolve().parents[2]
    _product, _tag = _sys.argv[1], _sys.argv[2]
    _ptr = _jload(_repo / "avatar-projects" / _product / "ship" / ("SHIP-CANDIDATE-%s.json" % _tag)) or {}
    _st = _FIN.finish_status(_repo, _product, _ptr.get("current_sha256"), tag=_tag)
    print("%s-ship-%s  %s  state %s  covered %d of %d  not applicable %s" % (_product, _tag, (_ptr.get("current_sha256") or "")[:12], _st["state"], len(_st["coverage"]["covered"]), len(_st["coverage"]["obligations"]),
                                                                           [x["id"] for x in _st["coverage"].get("not_applicable") or []]))
    print(checklist_text(_st.get("components")))
