"""Candidate records for a ship SUCCESSOR, derived from its predecessor's records and the successor's own measured bytes (avatar-agnostic apart from its arguments; standard library only).

    python -m tools.phase.successor_records --from z2g --to z2i --avatar lord-z --note "..." [--authority-words "..."] [--exception]

Writes manifests/<avatar>-ship-<to>.json, avatar-projects/<avatar>/ship/export-<to>.json, avatar-projects/<avatar>/ship/SHIP-CANDIDATE-<to>.json (a per-candidate pointer: the CURRENT pointer is not moved and nothing is promoted),
docs/r14/evidence/ship-unity/<to>-record.json and contracts/pipeline/runtime-diagnostics/<id>.json; with --exception also the restricted diagnostic local-test exception bound to the successor's own measured bytes
(factory/avatar/local_test_exception.py).  A successor never inherits its predecessor's exception: the record names its own avatar id and hashes, and the words recorded are the authority given for THIS candidate."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def swap(obj, a, b):
    """every string in a JSON document, with the predecessor's tag replaced by the successor's"""
    if isinstance(obj, str):
        return obj.replace(a, b)
    if isinstance(obj, list):
        return [swap(x, a, b) for x in obj]
    if isinstance(obj, dict):
        return {swap(k, a, b): swap(v, a, b) for k, v in obj.items()}
    return obj


def derive_still_open(root, avatar, old_tag, new_sha=None):
    """The successor's `still_open`: the technical defects of the PREDECESSOR candidate that are not closed on it, derived from the defect inventory (never hand-written).  Raises SystemExit (nonzero) when the predecessor's pointer or the
    inventory is missing, or when the derived list would be empty while the inventory still has an open technical defect for the lineage.  Returns {"open": {defect_id: symptom}, "_from_sha256": predecessor candidate sha256}."""
    root = Path(root)
    old_ptr_path = root / "avatar-projects" / avatar / "ship" / f"SHIP-CANDIDATE-{old_tag}.json"
    if not old_ptr_path.is_file():
        raise SystemExit(f"REFUSED: the predecessor's pointer {old_ptr_path.name} does not exist, so its open defects cannot be derived")
    from factory.avatar import defect_inventory as DI
    old_sha = json.loads(old_ptr_path.read_text(encoding="utf-8")).get("current_sha256")
    inv = DI.inventory(root, avatar)
    if not inv["present"]:
        raise SystemExit(f"REFUSED: no defect inventory exists for {avatar} (contracts/pipeline/defect-records.jsonl): still_open is derived, never hand-written, and an absent inventory is unknown, not empty")
    carried = DI.carried_forward(root, avatar, old_sha)
    unfinished = sorted(d["defect_id"] for d in DI.inventory(root, avatar, candidate_sha256=old_sha)["defects"] if d["kind"] == "technical" and d["status"] not in ("closed", "superseded", "withdrawn"))
    missing = [d for d in unfinished if d not in carried]
    if not carried and unfinished or missing:
        raise SystemExit("REFUSED: still_open would omit open technical defects of the lineage: " + ", ".join(missing or unfinished))
    if new_sha:
        # a defect CLOSED on the successor's own candidate (closure evidence bound to its hash) is not still open on it; everything else is carried forward
        closed_here = {d["defect_id"] for d in DI.inventory(root, avatar, candidate_sha256=new_sha)["defects"] if d["status"] == "closed"}
        carried = {k: v for k, v in carried.items() if k not in closed_here}
    return {"open": carried, "_from_sha256": old_sha}


def main(argv=None, repo=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="old", required=True)
    ap.add_argument("--to", dest="new", required=True)
    ap.add_argument("--avatar", required=True, help="the product id, e.g. lord-z")
    ap.add_argument("--note", required=True)
    ap.add_argument("--title", required=True, help="the avatar title (the manifest schema limits its length)")
    ap.add_argument("--authority-words", default="")
    ap.add_argument("--authority-by", default="Gary")
    ap.add_argument("--recorded", default="")
    ap.add_argument("--blend", default="", help="the successor's OWN source blend when it differs from the predecessor's (a Blender repair output); default: the predecessor's")
    ap.add_argument("--overwrite", action="store_true", help="rewrite records already written for this successor (same tag) from corrected inputs")
    ap.add_argument("--exception", action="store_true")
    ap.add_argument("--same-export-bytes", action="store_true", help="a successor that changes only the Unity side (controller, prefab): its FBX and blend must be byte-identical to the predecessor's, and that is verified")
    a = ap.parse_args(argv)
    root = Path(repo) if repo else REPO
    old_id, new_id = f"{a.avatar}-ship-{a.old}", f"{a.avatar}-ship-{a.new}"
    from factory.recipes import learning
    from factory.supervisor import lease as _lease
    diag = learning.production_refusals(*[p for p in (a.blend, _lease.builds_root(root) / "_unity" / new_id) if p])
    if diag:                                                      # a qualification copy never becomes a ship candidate
        raise SystemExit("successor records refused: " + "; ".join(diag))
    man_path = root / "manifests" / f"{old_id}.json"
    new_sha = None
    if man_path.is_file():                                                     # a missing predecessor manifest must not pre-empt the inventory refusal below
        _nb = Path(swap(json.loads(man_path.read_text(encoding="utf-8")), a.old, a.new)["avatar"]["blend_source"])
        new_sha = hashlib.sha256(_nb.read_bytes()).hexdigest() if _nb.is_file() else None
    still_open = derive_still_open(root, a.avatar, a.old, new_sha)            # refuses BEFORE any file is written
    man_old = json.loads(man_path.read_text(encoding="utf-8"))
    man = swap(man_old, a.old, a.new)
    fbx = Path(man["source_assets"]["fbx"])
    blend = Path(a.blend) if a.blend else (Path(man["avatar"]["blend_source"]))
    if a.blend:
        man["avatar"]["blend_source"] = str(blend).replace("\\", "/")              # the successor's OWN source blend, never the predecessor's
    if not fbx.is_file() or not blend.is_file():
        raise SystemExit(f"REFUSED: the successor's own export is missing: {fbx} / {blend}")
    fbx_sha, blend_sha = sha(fbx), sha(blend)
    old_fbx_sha = man_old["avatar"]["description"].split("sha256 ")[-1].rstrip(".")
    if fbx_sha == old_fbx_sha and not a.same_export_bytes:
        raise SystemExit("REFUSED: the successor's FBX has the predecessor's bytes (pass --same-export-bytes for a successor that changes only the Unity side)")
    if a.same_export_bytes:
        old_blend = sha(Path(man_old["avatar"]["blend_source"]))
        if fbx_sha != old_fbx_sha or blend_sha != old_blend:
            raise SystemExit("REFUSED: --same-export-bytes, but the successor's FBX/blend differ from the predecessor's")
    man["avatar"]["description"] = f"Ship candidate {a.new}, successor of {a.old}. Private. Not approved, not published, not worn. FBX sha256 {fbx_sha}."
    man["avatar"]["title"] = a.title
    (root / "manifests" / f"{new_id}.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8", newline="\n")

    ship = root / "avatar-projects" / a.avatar / "ship"
    exp_old = json.loads((ship / f"export-{a.old}.json").read_text(encoding="utf-8"))
    exp = swap(exp_old, a.old, a.new)
    # which normals the successor's FBX was exported with is the SUCCESSOR's own fact (written by the chain into its own record at export); the predecessor's is never inherited
    # the same for every export option that changes the bytes (2026-11-21: the concealed-skin settings were dropped here and the record then said "none")
    OWN_EXPORT_FACTS = ("normals_from", "conceal_under")
    for k in OWN_EXPORT_FACTS:
        exp.pop(k, None)
    own = ship / f"export-{a.new}.json"
    if own.is_file():
        own_doc = json.loads(own.read_text(encoding="utf-8"))
        if (own_doc.get("export") or {}).get("sha256") == fbx_sha:
            for k in OWN_EXPORT_FACTS:
                if k in own_doc:
                    exp[k] = own_doc[k]
    exp["export"].update({"path": str(fbx).replace("\\", "/"), "sha256": fbx_sha, "bytes": fbx.stat().st_size})
    exp["source_blend"], exp["source_sha256"], exp["note"] = str(blend).replace("\\", "/"), blend_sha, a.note
    exp["parent"] = {"tag": a.old, "fbx_sha256": old_fbx_sha}
    exp.pop("chain", None)
    (ship / f"export-{a.new}.json").write_text(json.dumps(exp, indent=1) + "\n", encoding="utf-8", newline="\n")

    ptr = swap(json.loads((ship / "CURRENT-SHIP-MASTER.json").read_text(encoding="utf-8")), a.old, a.new)
    ptr.update({"current": str(blend).replace("\\", "/"), "current_sha256": blend_sha, "promoted_utc": None, "supersedes": None,
                "succeeds": {"tag": a.old, "current_sha256": still_open["_from_sha256"]}, "still_open": still_open["open"], "still_open_source": "derived from contracts/pipeline/defect-records.jsonl (factory/avatar/defect_inventory.py), not hand-written",
                "scope": "PER-CANDIDATE POINTER for the local-test gate only. The CURRENT ship pointer is not moved. Not a promotion of any master and not a visual approval.",
                "reason": a.note})
    (ship / f"SHIP-CANDIDATE-{a.new}.json").write_text(json.dumps(ptr, indent=1) + "\n", encoding="utf-8", newline="\n")

    rec_old = json.loads((root / "docs/r14/evidence/ship-unity" / f"{a.old}-record.json").read_text(encoding="utf-8"))
    rec = swap(rec_old, a.old, a.new)
    rec.update({"candidate": a.new, "status": "REVIEW (not promoted, not approved)", "parent_fbx_sha256": old_fbx_sha, "fbx_sha256": fbx_sha, "blend_sha256": blend_sha,
                "export": {"sha256": fbx_sha}, "source_sha256": blend_sha, "source_blend": str(blend).replace("\\", "/"), "change": a.note})
    for k in ("parent_z2f_fbx_sha256", "baseline_z2e_fbx_sha256", "pose_solver_cause", "hip_note"):
        rec.pop(k, None)
    (root / "docs/r14/evidence/ship-unity" / f"{a.new}-record.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")

    man2 = json.loads((root / "manifests" / f"{new_id}.json").read_text(encoding="utf-8"))
    man2["provenance"]["export_record"] = f"docs/r14/evidence/ship-unity/{a.new}-record.json"
    man2["provenance"]["master_pointer"] = f"avatar-projects/{a.avatar}/ship/SHIP-CANDIDATE-{a.new}.json"
    (root / "manifests" / f"{new_id}.json").write_text(json.dumps(man2, indent=2) + "\n", encoding="utf-8", newline="\n")

    rd_old = root / "contracts/pipeline/runtime-diagnostics" / f"{old_id}.json"
    if rd_old.is_file() and not (root / "contracts/pipeline/runtime-diagnostics" / f"{new_id}.json").is_file():     # an existing declaration (it may name wiring this successor added) is never overwritten
        (root / "contracts/pipeline/runtime-diagnostics" / f"{new_id}.json").write_text(json.dumps(swap(json.loads(rd_old.read_text(encoding="utf-8")), a.old, a.new), indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"manifest": f"manifests/{new_id}.json", "fbx_sha256": fbx_sha, "blend_sha256": blend_sha}))

    if a.exception:
        from factory.avatar import local_test_exception as L
        if not (a.authority_words.strip() and a.recorded):
            raise SystemExit("REFUSED: an exception needs the authority's own words and the date they were given")
        manifest = json.loads((root / "manifests" / f"{new_id}.json").read_text(encoding="utf-8"))
        now = L.measure(root, manifest)
        if not now["referenced_controllers_and_assets"] or not now["prefab_sha256"] or not now["staged_fbx_sha256"]:
            raise SystemExit("REFUSED: the successor's Unity project does not hold its prefab, staged FBX and controllers yet: " + json.dumps({k: bool(v) for k, v in now.items()}))
        old = next(iter(L.documents_for(root, old_id)), None)
        doc = {"schema": L.SCHEMA, "id": f"{new_id}-windows-local-build-test", "scope": {"verbs": ["test"], "platform": "pc", "environment": "LOCAL_BUILD_TEST"},
               "authority": {"by": a.authority_by, "recorded": a.recorded, "words": a.authority_words}, "arm_visual_approval": "UNAPPROVED", "arm_process_evidence": "MISSING_UNRESOLVED",
               "forbids": sorted(L.REQUIRED_FORBIDS), "successors_inherit": False,
               "predecessor_exception_not_inherited": (old or {}).get("id"),
               "bound": {k: now[k] for k in ("avatar_id", "manifest_sha256", "fbx_sha256", "staged_fbx_sha256", "prefab", "prefab_sha256", "base_prefabs", "referenced_controllers_and_assets")},
               "enforced_by": (old or {}).get("enforced_by", [])}
        out = root / L.EXCEPTION_DIR / f"{new_id}-windows-local-build-test.json"
        out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("exception written", out.name)


if __name__ == "__main__":
    main()
