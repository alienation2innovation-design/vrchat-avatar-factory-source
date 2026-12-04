"""Fail-closed recipe COVERAGE: which recipe each production region/stage requires.

Root cause this closes (Relay eye failure, 2026-10-07): a successful Lord Z method existed only
in a lineage's history. Resolution of recipes was *best effort* -- an empty resolution silently
authorised production. Here every region/stage belongs to a declared category
(`contracts/coverage/recipe-coverage.json`); a COVERED category names the recipes it REQUIRES, and
plans/writers refuse when they do not resolve; a GAP category is a stated absence a plan must
acknowledge by name; EXEMPT carries a reason; an UNDECLARED region refuses.

    cats = classify(repo, regions=["face"], text="...")        # [category docs], raises on undeclared
    gaps = require_plan_coverage(repo, resolved_set, regions, text, acknowledged=[...])
    require_stage_recipes(repo, stage, bound_recipe_set)       # writer-side, by stage name
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from factory import recipes as R

SCHEMA = "af-recipe-coverage/1"
PATH = Path("contracts") / "coverage" / "recipe-coverage.json"
STATUSES = ("COVERED", "GAP", "EXEMPT")


class CoverageRefused(Exception):
    """Recipe coverage does not allow this work."""


def load(repo_root) -> dict:
    full = Path(repo_root) / PATH
    try:
        raw = full.read_bytes()
        doc = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise CoverageRefused(f"recipe coverage contract {PATH.as_posix()} is missing or unreadable ({exc}); "
                              f"with no coverage declared no production region may be authorised")
    bad = problems(repo_root, doc)
    if bad:
        raise CoverageRefused(f"{PATH.as_posix()} is invalid: " + "; ".join(bad))
    doc["_sha256"] = hashlib.sha256(raw).hexdigest()
    return doc


def problems(repo_root, doc) -> list:
    out = []
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [f"schema must be {SCHEMA!r}"]
    ids, seen_regions = set(), {}
    try:
        known = {d["recipe_id"] for d in R.load_all(repo_root)}
    except R.RecipeError as exc:
        return [f"recipes cannot be loaded: {exc}"]
    for c in doc.get("categories") or []:
        cid = c.get("id")
        if not cid or cid in ids:
            out.append(f"category id {cid!r} is missing or duplicated")
        ids.add(cid)
        st = c.get("status")
        if st not in STATUSES:
            out.append(f"{cid}: status {st!r}; allowed {list(STATUSES)}")
        req = c.get("required_recipes")
        if not isinstance(req, list):
            out.append(f"{cid}: required_recipes must be a list")
            continue
        if st == "COVERED" and not req:
            out.append(f"{cid}: COVERED but requires no recipe")
        if st != "COVERED" and req:
            out.append(f"{cid}: {st} must not name required recipes")
        if st in ("GAP", "EXEMPT") and not str(c.get("reason") or "").strip():
            out.append(f"{cid}: {st} needs a reason")
        for rid in req:
            if rid not in known:
                out.append(f"{cid}: requires recipe {rid!r}, which is not registered")
        for r in c.get("regions") or []:
            if r in seen_regions:
                out.append(f"region {r!r} is declared by both {seen_regions[r]} and {cid}")
            seen_regions[r] = cid
    if not ids:
        out.append("no categories declared")
    return out


def _by_region(doc):
    return {r: c for c in doc["categories"] for r in c.get("regions") or []}


def _by_keywords(doc, text):
    low = (text or "").lower()
    hits = []
    for c in doc["categories"]:
        if any(re.search(r"\b" + re.escape(w.lower()) + r"\b", low) for w in c.get("keywords") or []):
            hits.append(c)
    return hits


def classify(repo_root, *, regions=(), text="") -> list:
    """Categories the work belongs to: every declared region, plus keyword hits in its words.
    An undeclared region, or work that classifies to nothing, REFUSES."""
    doc = load(repo_root)
    table = _by_region(doc)
    cats, order = {}, []
    for r in regions or []:
        c = table.get(r)
        if c is None:
            raise CoverageRefused(f"region {r!r} is declared in no recipe-coverage category; declare it in "
                                  f"{PATH.as_posix()} (COVERED, GAP or EXEMPT) before any plan may authorise it")
        if c["id"] not in cats:
            cats[c["id"]] = c
            order.append(c["id"])
    for c in _by_keywords(doc, text):
        if c["id"] not in cats:
            cats[c["id"]] = c
            order.append(c["id"])
    if not cats:
        raise CoverageRefused("the work names no declared region and its words match no recipe-coverage "
                              "category; an unclassified plan cannot be authorised (pass --region, or add "
                              "the region to the coverage contract)")
    return [cats[i] for i in order]


def category_for_stage(repo_root, stage):
    doc = load(repo_root)
    low = str(stage or "").lower()
    hits = [c for c in doc["categories"] if any(p in low for p in c.get("stage_patterns") or [])]
    # COVERED categories win over GAP/EXEMPT on a shared pattern: the stricter requirement applies
    hits.sort(key=lambda c: 0 if c["status"] == "COVERED" else 1)
    return hits


def require_plan_coverage(repo_root, recipe_set, regions, text, acknowledged=()) -> dict:
    """Refuse unless every COVERED category's required recipes resolved into `recipe_set` and every
    GAP category is acknowledged by name. Returns the coverage binding the plan records."""
    cats = classify(repo_root, regions=regions, text=text)
    have = {r["recipe_id"] for r in (recipe_set or {}).get("recipes") or []}
    ack = set(acknowledged or ())
    gaps, missing = [], []
    for c in cats:
        if c["status"] == "COVERED":
            miss = [r for r in c["required_recipes"] if r not in have]
            if miss:
                missing.append(f"{c['id']} requires {miss}")
        elif c["status"] == "GAP":
            if c["id"] not in ack:
                missing.append(f"{c['id']} is a recipe GAP ({c['reason']}); acknowledge it by name "
                               f"(--acknowledge-recipe-gap {c['id']}) to plan work without a recipe")
            gaps.append({"category": c["id"], "reason": c["reason"]})
    if missing:
        raise CoverageRefused("recipe coverage refuses this plan: " + "; ".join(missing))
    doc = load(repo_root)
    return {"coverage_sha256": doc["_sha256"], "categories": [c["id"] for c in cats],
            "recipe_gaps": gaps, "acknowledged": sorted(ack & {g["category"] for g in gaps})}


def require_stage_recipes(repo_root, stage, bound_recipe_set, region=None) -> list:
    """Writer-side: the categories a stage (by name) or its region falls in; every COVERED one needs its
    recipes bound in the plan the writer inherits. A stage with neither a mapped name nor a mapped
    region refuses (undeclared stage)."""
    doc = load(repo_root)
    hits = category_for_stage(repo_root, stage)
    if region is not None:
        c = _by_region(doc).get(region)
        if c is None and not hits:
            raise CoverageRefused(f"region {region!r} of stage {stage!r} is declared in no recipe-coverage category")
        if c is not None and c not in hits:
            hits.append(c)
    if not hits:
        raise CoverageRefused(f"stage {stage!r} matches no recipe-coverage category; declare its "
                              f"stage_patterns in {PATH.as_posix()}")
    have = {r["recipe_id"] for r in (bound_recipe_set or {}).get("recipes") or []}
    missing = [(c["id"], r) for c in hits if c["status"] == "COVERED" for r in c["required_recipes"]
               if r not in have]
    if missing:
        raise CoverageRefused(f"stage {stage!r} requires recipe(s) {[r for _, r in missing]} "
                              f"({', '.join(sorted({c for c, _ in missing}))}) but the plan it runs under "
                              f"bound {sorted(have) or 'no recipes'}; open a new plan so they resolve")
    return [c["id"] for c in hits]


def audit(repo_root, product=None) -> dict:
    """Coverage report: every category, plus every writer region/stage in avatar-projects."""
    doc = load(repo_root)
    table = _by_region(doc)
    rows = [{"category": c["id"], "status": c["status"], "required": c["required_recipes"],
             "regions": c.get("regions"), "reason": c.get("reason")} for c in doc["categories"]]
    unmapped = []
    root = Path(repo_root) / "avatar-projects"
    for p in sorted(root.glob("*/PROJECT.json")) if root.is_dir() else []:
        if product and p.parent.name != product:
            continue
        w = (json.loads(p.read_text("utf-8")).get("writers") or {})
        for name, spec in w.items():
            reg, stage = spec.get("region"), spec.get("stage") or name
            if reg not in table and not category_for_stage(repo_root, stage):
                unmapped.append({"product": p.parent.name, "writer": name, "region": reg, "stage": stage})
    return {"coverage_sha256": doc["_sha256"], "categories": rows, "unmapped_writers": unmapped}
