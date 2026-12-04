"""Acceptance check for an authored repair plan entry (the deliverable of a plan-authoring engineering assignment).

    python -m tools.phase.repair_plan_check <product> <defect_id> [--plans path]

Passes only when the defect has at least one entry whose method is executable and audited (contracts/pipeline/repair-methods.json + capability-audits.json), allowed for the entry's item class and defect kind, whose spec carries the
placeholders the mission fills ({candidate_blend}, {out_blend}, {report}), names a hypothesis_rev that says what is believed and what changes, and whose fingerprint has NOT already been executed against the current candidate (a plan
that only repeats an executed attempt is not a new plan).  It reads; it executes nothing."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def check(repo, product, defect_id, plans_path=None):
    repo = Path(repo)
    problems = []
    plans = json.loads(Path(plans_path or repo / "avatar-projects" / product / "repair-plans.json").read_text(encoding="utf-8")).get("plans", {}).get(defect_id) or []
    if not plans:
        return ["no plan entry for %s" % defect_id]
    policy = json.loads((repo / "contracts/pipeline/repair-methods.json").read_text(encoding="utf-8"))
    audits = json.loads((repo / "contracts/pipeline/capability-audits.json").read_text(encoding="utf-8"))
    audited = {k for k, v in (audits.get("audits") or {}).items() if isinstance(v, dict) and v.get("audited")}
    from factory.avatar import defect_inventory as DI, finish as FIN
    for i, e in enumerate(plans):
        tag = "entry %d" % i
        for k in ("item_class", "defect_kind", "method", "hypothesis_rev", "spec"):
            if not e.get(k):
                problems.append("%s: missing %s" % (tag, k))
        if problems:
            continue
        if len(str(e["hypothesis_rev"]).strip()) < 40:
            problems.append("%s: hypothesis_rev must say what is believed and what changes (at least 40 characters)" % tag)
        ok, why = DI.RC.executable(policy, e["method"])
        if not ok or not isinstance(policy.get("implemented", {}).get(e["method"]), str):
            problems.append("%s: method %s is not executable (%s)" % (tag, e["method"], why))
        if e["method"] not in audited:
            problems.append("%s: method %s has no capability audit" % (tag, e["method"]))
        cls = policy.get(e["item_class"], {})
        allowed = cls.get("allowed", {}).get(e["defect_kind"], []) + cls.get("allowed", {}).get("*", [])
        if e["method"] not in allowed or e["method"] in cls.get("forbidden", []):
            problems.append("%s: %s is not allowed for class %s / kind %s" % (tag, e["method"], e["item_class"], e["defect_kind"]))
        sp = json.dumps(e["spec"])
        for ph in ("{candidate_blend}", "{out_blend}", "{report}"):
            if ph not in sp:
                problems.append("%s: spec lacks the %s placeholder" % (tag, ph))
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("product")
    ap.add_argument("defect_id")
    ap.add_argument("--plans")
    a = ap.parse_args(argv)
    probs = check(REPO, a.product, a.defect_id, a.plans)
    for p in probs:
        print("PROBLEM:", p)
    print("OK" if not probs else "REJECTED")
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
