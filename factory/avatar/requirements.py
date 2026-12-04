"""A defect's requirements are append-only: a later `open` may ADD requirements or TIGHTEN them, never remove or loosen one.

Why.  `defect_inventory._fold` used to take every `open` event as the new base, so an agent could re-open a defect with a weaker threshold, without the required views or visual review, or as an aesthetic choice, and then close it.  The first open of a defect is its ROOT; every later open is
compared with the requirements in force at that moment.  An open that loosens anything is not folded (the reader reports it, the store keeps it, so history stays auditable) unless it carries an `amendment` whose `authority_ref` RESOLVES against a recorded ruling.  An arbitrary citation string
authorizes nothing.

Requirement shape (derived from an open event, nothing new is stored):
  kind, component, reference_views (set of path+sha), visual (bool: a textual criterion, `purpose` appearance/shape, `requires_visual_review`), views (set), clauses (numeric: metric, op, value; a criterion may also list `all_of` clauses)
Allowed later: same kind/component, references and views supersets, visual not lowered, every earlier clause still implied (same metric and op, value not looser), extra clauses.

Authority refs that resolve (all checked against files that already exist, per product):
  {"kind": "chronicle_decided", "event_id": ...}   a Chronicle `decided` event whose actor is Gary and whose headline/scope names the defect id or component
  {"kind": "candidate_ruling", "sha256": ...}      an entry of avatar-projects/<product>/candidate-rulings.json
Pure Python; avatar-agnostic."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

LOOSER = {"<": lambda new, old: new <= old, "<=": lambda new, old: new <= old, ">": lambda new, old: new >= old, ">=": lambda new, old: new >= old, "==": lambda new, old: new == old}


def clauses(crit):
    """Numeric clauses of a criterion: its own metric/op/value plus `all_of`."""
    out = []
    if isinstance(crit, dict):
        if crit.get("metric"):
            out.append((crit["metric"], crit.get("op"), crit.get("value")))
        for c in crit.get("all_of") or []:
            if isinstance(c, dict) and c.get("metric"):
                out.append((c["metric"], c.get("op"), c.get("value")))
    return out


def is_visual(crit):
    """A textual criterion (no numeric metric at all), or one that asks for appearance review, needs a view review; numeric clauses do not replace it."""
    if not isinstance(crit, dict):
        return True
    return (not crit.get("metric") and not crit.get("all_of")) or crit.get("purpose") in ("appearance", "shape") or crit.get("requires_visual_review") is True or bool(crit.get("views"))


def requirement(open_event):
    crit = open_event.get("closure_criterion") or {}
    return {"kind": open_event.get("kind"), "component": open_event.get("component"),
            "references": sorted((r.get("path"), r.get("sha256")) for r in open_event.get("reference_views") or [] if isinstance(r, dict)),
            "visual": is_visual(crit), "views": sorted(crit.get("views") or []), "clauses": clauses(crit)}


def requirements_sha256(req, prev_sha=""):
    return hashlib.sha256((prev_sha + json.dumps(req, sort_keys=True, separators=(",", ":"))).encode()).hexdigest()


def amendment_problems(prev, new):
    """Why `new` loosens `prev` (empty = a superset: same or tighter, possibly with added requirements)."""
    out = []
    if new["kind"] != prev["kind"]:
        out.append("kind changed %s -> %s" % (prev["kind"], new["kind"]))
    if new["component"] != prev["component"]:
        out.append("component changed %s -> %s" % (prev["component"], new["component"]))
    miss = set(map(tuple, prev["references"])) - set(map(tuple, new["references"]))
    if miss:
        out.append("%d reference file(s) dropped" % len(miss))
    if prev["visual"] and not new["visual"]:
        out.append("the visual review requirement was dropped (a numeric clause does not replace it)")
    dropped_views = set(prev["views"]) - set(new["views"])
    if dropped_views:
        out.append("required views dropped: %s" % sorted(dropped_views))
    for metric, op, value in prev["clauses"]:
        match = [(o, v) for m, o, v in new["clauses"] if m == metric and o == op]
        if not match:
            out.append("requirement %s %s %s was removed or its operator changed" % (metric, op, value))
        elif op in LOOSER and isinstance(value, (int, float)) and not any(isinstance(v, (int, float)) and LOOSER[op](v, value) for o, v in match):
            out.append("requirement %s %s %s was loosened to %s" % (metric, op, value, [v for o, v in match]))
    return out


def authority_resolves(repo, product, ref, defect_id, component):
    """(ok, why) for an amendment's authority_ref against the product's EXISTING recorded rulings."""
    repo = Path(repo)
    if not isinstance(ref, dict):
        return False, "no authority_ref (a citation string authorizes nothing)"
    kind = ref.get("kind")
    if kind == "candidate_ruling":
        p = repo / "avatar-projects" / product / "candidate-rulings.json"
        try:
            rows = json.loads(p.read_text(encoding="utf-8")).get("rulings", [])
        except (OSError, ValueError):
            return False, "candidate-rulings.json is not readable"
        hit = [r for r in rows if r.get("sha256") == ref.get("sha256")]
        return (True, "") if hit else (False, "no such candidate ruling")
    if kind == "chronicle_decided":
        for av in {product, "lord-zyvrax"} if product == "lord-z" else {product}:
            p = repo / "chronicle" / av / "events.jsonl"
            if not p.is_file():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("event_id") == ref.get("event_id"):
                    if e.get("event_type") != "decided" or e.get("actor_type") != "gary":
                        return False, "the chronicle event is not a recorded decision of Gary"
                    text = " ".join(str(e.get(k, "")) for k in ("headline", "scope", "user_quote")).lower()
                    if str(defect_id).lower() in text or (component and str(component).lower() in text):
                        return True, ""
                    return False, "the decision does not name this defect or component"
        return False, "no such chronicle event"
    return False, "unknown authority_ref kind %r" % kind
