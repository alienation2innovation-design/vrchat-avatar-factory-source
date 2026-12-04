"""Reconcile the z3c defect records (Lead, 2026-10-29).  Idempotent; every step is an append to the existing stores, nothing is rewritten or deleted.

1. The nine original defects keep their ORIGINAL requirements and gain an inspection requirement (a superset amendment): the views and the coverage obligation whose clean inspection must accompany any numeric clause.
2. The earlier inspections (bound to the bundle hash by mistake, findings unclassified) are REUSED only through tools/af/inspection_reuse.py: their captures are re-validated against the candidate through the real
   chain, and each finding is classified here by the Lead from the worker's recorded notes (findings that match a named defect JOIN it; guesses are HYPOTHESIS; framing complaints are CAPTURE_FAILURE).
3. The 26 records the earlier inspection opened are retired with a `superseded_record` disposition whose replacement keeps the requirement: the named defect when the finding joined it, otherwise the covered obligation
   (honoured only after a clean inspection of those views on the candidate).  History stays.
Run:  python avatar-projects/lord-z/ship/finish_reconcile_z3c.py"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from factory.avatar import defect_inventory as DI  # noqa: E402
from tools.af import inspect_worker as IW, inspection_reuse as RU  # noqa: E402
from tools.phase import lord_z_mission_handlers as H  # noqa: E402
from tools.phase import repair_cycle as RC  # noqa: E402

PRODUCT = "lord-z"
LINEAGE = "lord-z/base-v1/clothing-ready/ship"
AVATAR_ID = "lord-z-ship-z3c"
CLASSIFIER = "Lead (Claude Code), from the inspecting worker's recorded notes, 2026-10-29"

# defect -> (obligation, views that must be inspected clean in addition to any numeric clause)
AMEND = {"lz-eyelid-sheet": (["eyes_closed|appearance"], ["blink100_eyes", "blink50_eyes", "neutral_eyes"]),
         "lz-nostril-speckle": (["nose|appearance"], ["neutral_face"] + [v + "_face" for v in ("v_CH", "v_DD", "v_E", "v_FF", "v_PP", "v_RR", "v_SS", "v_TH", "v_aa", "v_ih", "v_kk", "v_nn", "v_oh", "v_ou", "v_sil")]),
         "lz-lip-edge-zigzag": (["mouth_visemes|appearance", "mouth_close|appearance"], ["v_aa_mouth", "v_E_mouth", "v_SS_mouth", "v_ih_mouth", "v_oh_mouth", "v_ou_mouth", "v_aa_mouthclose", "v_E_mouthclose", "v_ih_mouthclose", "v_oh_mouthclose", "v_ou_mouthclose", "v_SS_mouthclose"]),
         "lz-tongue-visibility": (["mouth_visemes|appearance", "mouth_close|appearance"], ["v_aa_mouth", "v_E_mouth", "v_ih_mouth", "v_oh_mouth", "v_ou_mouth", "v_aa_mouthclose", "v_E_mouthclose", "v_ih_mouthclose", "v_oh_mouthclose", "v_ou_mouthclose"]),
         "lz-collar-profile": (["collar|appearance", "whole_avatar|appearance"], ["collar_front", "collar_threeq", "collar_back", "collar_close_front", "collar_close_threeq", "rest_front", "rest_back"]),
         "lz-tail-opening": (["whole_avatar|appearance", "clothing_poses|appearance"], ["rest_back", "crouch_back"]),
         "lz-side-flap-stretch": (["whole_avatar|appearance", "clothing_poses|appearance"], ["rest_front", "rest_threeq", "crouch_back", "sit_threeq", "lhip90_back", "rhip90_back"]),
         "lz-banner-burial": (["clothing_poses|appearance"], ["crouch_side", "crouch_back", "sit_threeq", "lcrouch_side"]),
         "lz-trouser-clipping": (["clothing_poses|appearance"], ["sit_threeq", "crouch_side", "crouch_back"])}


def C(cat, region=None, issue="other"):
    return {"category": cat, "region_id": region, "issue_class": issue}


CONF, HYP, CAP = "CONFIRMED_DEFECT", "HYPOTHESIS", "CAPTURE_FAILURE"
CLASSIFICATION = {
    "whole_avatar|appearance": {"rest_front": [C(CONF, "side_strip", "edge_jagged"), C(CAP)], "rest_side": [C(HYP), C(HYP)], "rest_back": [C(HYP), C(CONF, "collar_edge", "fold"), C(CONF, "tail_opening", "fold")],
                                "rest_threeq": [C(CONF, "side_strip", "edge_jagged"), C(CAP)]},
    "clothing_poses|appearance": {"crouch_side": [C(CONF, "banner", "stretch")], "crouch_back": [C(CONF, "banner", "fold"), C(HYP)], "sit_threeq": [C(CONF, "banner", "fold"), C(HYP)],
                                  "lcrouch_side": [C(CONF, "banner", "stretch"), C(HYP), C(HYP)]},
    "eyes_closed|appearance": {"blink100_eyes": [C(CONF, "eyelid_edge", "speckle"), C(CONF, "lid_skin", "seam")], "blink50_eyes": [C(CONF, "eyelid_edge", "edge_jagged"), C(CONF, "lid_skin", "speckle")]},
    "mouth_visemes|appearance": {"v_aa_mouth": [C(CONF, "mouth_interior", "fold"), C(HYP)], "v_E_mouth": [C(CONF, "mouth_interior", "fold"), C(CONF, "lip_edge", "edge_jagged")], "v_SS_mouth": [C(CONF, "lip_edge", "edge_jagged")]},
    "nose|appearance": {},
}


def old_defect_id(prod, obligation, view, symptom):
    return "insp-" + hashlib.sha256(("%s|%s|%s|%s" % (prod, obligation, view, symptom)).encode()).hexdigest()[:10]


def amend(cand):
    inv = {d["defect_id"]: d for d in DI.inventory(REPO, PRODUCT, LINEAGE, cand)["defects"]}
    for did, (oid, views) in AMEND.items():
        d = inv[did]
        crit = dict(d["closure_criterion"])
        if crit.get("inspection") and set(views) <= set(crit.get("views") or []) and list(crit.get("obligations") or []) == list(oid):
            continue
        crit.update(inspection=True, requires_visual_review=True, views=sorted(set(views) | set(crit.get("views") or [])), obligation=oid[0], obligations=list(oid))
        RC.append_event({"event": "open", "defect_id": did, "product": PRODUCT, "lineage": LINEAGE, "component": d["component"], "candidate_sha256": cand, "region": d["region"], "symptom": d["symptom"],
                         "kind": d["kind"], "measured": d["measured"] or {}, "hypotheses": d["hypotheses"], "owner": d["owner"], "dependencies": d["dependencies"], "authority": d["authority"],
                         "closure_criterion": crit, "reference_views": d["reference_views"], "candidate_views": d["candidate_views"]}, repo=REPO)
        print("amended", did)


def reuse_all(cand, cand_path):
    cfg = json.loads((REPO / "avatar-projects" / PRODUCT / "mission.json").read_text(encoding="utf-8"))
    spec = {"avatar_id": AVATAR_ID}
    out = {}
    for p in sorted((REPO / "builds/_missions" / PRODUCT / "inspections").glob("inspection-*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        if doc.get("reused_from") or doc.get("candidate_sha256") == cand or doc["obligation"] not in CLASSIFICATION:
            continue
        groups = {Path(v["image"]["path"]).parent.name for v in doc["views"]}
        group = groups.pop()
        imgs = [v["image"]["path"] for v in doc["views"]]
        run = IW.write_capture_run(REPO, REPO / "builds/_missions" / PRODUCT / "captures" / ("reuse-run-%s-%s.json" % (doc["obligation"].replace("|", "_"), doc["run_id"])), cand, imgs,
                                   "Unity Editor captures of the candidate project (re-validated)", chain=H.capture_chain(REPO, cfg, spec, group, cand_path))
        res = RU.reuse(REPO, PRODUCT, LINEAGE, cand, p, run["path"], CLASSIFICATION[doc["obligation"]], CLASSIFIER)
        print("reuse", doc["obligation"], {k: res.get(k) for k in ("valid", "covered", "opened", "joined", "inconclusive", "problems")})
        out[str(p)] = (doc, res)
    return out


def retire(cand, reused):
    inv = {d["defect_id"]: d for d in DI.inventory(REPO, PRODUCT, LINEAGE, cand)["defects"]}
    for p, (doc, res) in reused.items():
        if not res.get("valid"):
            continue
        cls = CLASSIFICATION[doc["obligation"]]
        known = json.loads((REPO / "avatar-projects" / PRODUCT / "coverage.json").read_text(encoding="utf-8")).get("known_defects") or {}
        item = doc["obligation"].split("|")[0]
        for v in doc["views"]:
            for f, c in zip(v.get("findings") or [], cls.get(v["view"]) or []):
                oid = old_defect_id(PRODUCT, doc["obligation"], v["view"], f.get("symptom", ""))
                if oid not in inv or inv[oid]["status"] in ("withdrawn", "closed"):
                    continue
                target = known.get("%s|%s" % (item, c["region_id"])) if c["category"] == CONF else None
                by = target or "obligation:%s" % doc["obligation"]
                RC.append_event({"event": "disposition", "defect_id": oid, "product": PRODUCT, "lineage": LINEAGE, "component": inv[oid]["component"], "candidate_sha256": inv[oid]["candidate_sha256"],
                                 "disposition": {"status": "superseded_record", "superseded_by": by,
                                                 "authority": {"scope": "record correction of an agent-found inspection record", "citation": "bound to the bundle hash and unclassified; re-validated and reclassified in %s (%s)" % (res["document_path"], CLASSIFIER)}}}, repo=REPO)
                print("retire", oid, "->", by)


def retire_misopened(cand):
    """Findings of the reuse documents that matched a NAMED defect but were opened as new inspection defects (a region-id spelling mismatch in the join, fixed in factory/avatar/coverage.py) are retired into the named defect."""
    from factory.avatar import coverage as CV
    known = json.loads((REPO / "avatar-projects" / PRODUCT / "coverage.json").read_text(encoding="utf-8")).get("known_defects") or {}
    norm = {"%s|%s" % (CV._slug(k.split("|")[0]), CV._slug(k.split("|")[1])): v for k, v in known.items()}
    inv = {d["defect_id"]: d for d in DI.inventory(REPO, PRODUCT, LINEAGE, cand)["defects"]}
    for p in sorted((REPO / "builds/_missions" / PRODUCT / "inspections").glob("inspection-*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        if not (doc.get("worker") or {}).get("kind", "").startswith("reuse of inspection"):
            continue
        item = doc["obligation"].split("|")[0]
        for v in doc["views"]:
            for f in v.get("findings") or []:
                if f.get("category") != CONF:
                    continue
                target = norm.get("%s|%s" % (CV._slug(item), CV._slug(f.get("region_id"))))
                did = CV.defect_identity(PRODUCT, item, f.get("region_id"), f.get("issue_class"))
                if target and did in inv and inv[did]["status"] not in ("withdrawn", "closed") and did != target:
                    RC.append_event({"event": "disposition", "defect_id": did, "product": PRODUCT, "lineage": LINEAGE, "component": inv[did]["component"], "candidate_sha256": inv[did]["candidate_sha256"],
                                     "disposition": {"status": "superseded_record", "superseded_by": target,
                                                     "authority": {"scope": "record correction of an agent-found inspection record", "citation": "opened as a new defect by a join-key spelling mismatch; the finding belongs to %s (%s)" % (target, CLASSIFIER)}}}, repo=REPO)
                    print("retire misopened", did, "->", target)


def main():
    from factory.avatar import finish as FIN
    manifest = json.loads((REPO / "manifests" / ("%s.json" % AVATAR_ID)).read_text(encoding="utf-8"))
    product, tag, cand = FIN.resolve_candidate(REPO, manifest)
    ptr = json.loads((REPO / "avatar-projects" / product / "ship" / ("SHIP-CANDIDATE-%s.json" % tag)).read_text(encoding="utf-8"))
    cand_path = ptr.get("candidate_path") or ptr["current"]
    amend(cand)
    reused = reuse_all(cand, cand_path)
    retire(cand, reused)
    retire_misopened(cand)
    st = FIN.finish_status(REPO, PRODUCT, cand, tag=tag)
    print(st["state"], "technical_open", len(st["technical_open"]), "unverified", len(st["coverage"]["unverified"]), "withdrawn", len(st.get("withdrawn", [])))


if __name__ == "__main__":
    main()
