"""Cheap fixture avatars for the finish mission: a tmp repo with a ship manifest, a SHIP-CANDIDATE pointer, v2 defect rows with numeric criteria and a scripted handler module.  No Blender, no Unity.
Two different toy avatars (different components, defect ids, metrics) exercise the same machinery; shared code names neither."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tools.phase import repair_cycle as RC

HANDLERS = "tests.fixtures.finish_mission.handlers"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def make(tmp, name, defects, script=None, resources=None, cfg=None, aesthetic=None, obligations=None):
    """defects: [(defect_id, component, metric)]; script: {defect_id: ["fail", "missing", "ok"]} consumed one step per handler call."""
    tmp = Path(tmp)
    product, lineage = name, "%s/line" % name
    cand = tmp / ("%s-candidate.bin" % name)
    cand.write_bytes(("candidate of " + name).encode())
    csha = sha(cand.read_bytes())
    (tmp / "manifests").mkdir(parents=True, exist_ok=True)
    avatar_id = "%s-t1" % name
    (tmp / "manifests" / ("%s.json" % avatar_id)).write_text(json.dumps({"provenance": {"master_pointer": "avatar-projects/%s/ship/SHIP-CANDIDATE-t1.json" % product}}), encoding="utf-8")
    ptr = tmp / "avatar-projects" / product / "ship" / "SHIP-CANDIDATE-t1.json"
    ptr.parent.mkdir(parents=True, exist_ok=True)
    ptr.write_text(json.dumps({"current_sha256": csha, "still_open": {}, "supersedes": None, "candidate_path": str(cand)}), encoding="utf-8")
    ref = tmp / "refs" / "baseline.json"
    ref.parent.mkdir(exist_ok=True)
    ref.write_bytes(b"baseline")
    view = {"path": "refs/baseline.json", "sha256": sha(b"baseline")}
    for did, comp, metric in defects:
        RC.append_event({"event": "open", "defect_id": did, "product": product, "lineage": lineage, "component": comp, "candidate_sha256": csha, "region": comp, "symptom": "%s is defective" % did, "kind": "technical",
                         "measured": {metric: 9.0}, "hypotheses": ["h"], "owner": "Lead", "dependencies": [], "authority": {"scope": "toy mission", "citation": "fixture"},
                         "closure_criterion": {"text": "%s at most 1" % metric, "metric": metric, "op": "<=", "value": 1.0}, "reference_views": [view], "candidate_views": [view]}, repo=tmp)
    for did, comp in aesthetic or []:
        RC.append_event({"event": "open", "defect_id": did, "product": product, "lineage": lineage, "component": comp, "candidate_sha256": csha, "region": comp, "symptom": "a choice", "kind": "aesthetic_choice",
                         "measured": {}, "hypotheses": [], "owner": "Gary", "dependencies": [], "authority": {"scope": "toy mission", "citation": "fixture"}, "closure_criterion": {"text": "Gary chooses"},
                         "reference_views": [view], "candidate_views": [view]}, repo=tmp)
    handler = HANDLERS + ":repair"
    mcfg = {"handlers": {a: handler for a in ("PREPARE_REPAIR", "REASSESS_REPAIR", "VERIFY_REPAIR", "VERIFY_EXISTING_EVIDENCE")}, "resources": resources or {}, "cycle_seconds": 0.3, "stale_seconds": 4.0,
            "restart_backoff_seconds": 0.2, "wait_deadline_cycles": 200}
    mcfg["handlers"]["ENGINEER"] = HANDLERS + ":engineer"
    mcfg["handlers"].update({"INSPECT": HANDLERS + ":cover", "MEASURE": HANDLERS + ":cover"})
    (tmp / "avatar-projects" / product / "coverage.json").write_text(json.dumps({"require_build": False, "obligations": obligations or []}), encoding="utf-8")
    mcfg.update(cfg or {})
    (tmp / "avatar-projects" / product / "mission.json").write_text(json.dumps(mcfg, indent=1), encoding="utf-8")
    (tmp / "fixture-script.json").write_text(json.dumps(script or {d[0]: ["ok"] for d in defects}), encoding="utf-8")
    return {"repo": tmp, "product": product, "avatar_id": avatar_id, "sha": csha, "lineage": lineage, "candidate": cand, "defects": {d[0]: d for d in defects}}
