"""Hand repair 2: region-aware weight repair with a frozen-set proof.

Stage args: --blend <in.blend> --regions <regions.json>
            --out-blend <new.blend> --report <json>
            [--mode leak|palm|webpalm|leak+webpalm] [--palm-keep 0.5]

Reads the INDEPENDENT regions (hr2_regions; mesh + landmarks, no weights)
and applies `hr2_plan` to the labelled vertices only. Proves, by hash, that
everything except the touched vertices' weights is identical: coordinates,
shape keys, UVs, materials, topology, bones, transforms, and every untouched
vertex's weights bit-for-bit. The input is opened in memory, never saved.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402

from blender_scripts.authoring.hand import hr2_plan  # noqa: E402
from blender_scripts.authoring.hand.hr_probe import load, weights_digest  # noqa: E402
from blender_scripts.authoring.hand.hr_weights import fingerprints  # noqa: E402


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--regions", required=True)
    ap.add_argument("--out-blend", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--mode", default="leak")
    ap.add_argument("--palm-keep", type=float, default=0.5)
    ap.add_argument("--avatar", default="lord-z")
    a = ap.parse_args(argv)
    regions = json.load(open(a.regions, encoding="utf-8"))
    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    before, w_before = fingerprints(mesh, armature)
    w_sha_before = weights_digest(mesh)
    groups = {g.name: g for g in mesh.vertex_groups}
    modes = set(a.mode.split("+"))
    touched, log = [], []
    for vs, label in sorted(regions["labels"].items(),
                            key=lambda kv: int(kv[0])):
        v = int(vs)
        raw = dict(w_before[v])
        side = label.split(":")[1]
        palm_bone = skin._palm_bone(side)
        result = None
        if modes & {"leak", "palm", "foreign2palm"}:
            result = hr2_plan.plan_vertex(
                raw, label, palm_bone,
                mode="palm" if "palm" in modes else "leak",
                palm_keep=a.palm_keep,
                hop=(None if "foreign2palm" in modes else
                     (regions.get("hop_to_region_boundary") or {}).get(vs)),
                to_palm="foreign2palm" in modes)
            if result is not None:
                raw2 = result[0]
        else:
            raw2 = raw
        if "webpalm" in modes and label.startswith("WEB"):
            cur = result[0] if result is not None else raw
            r2 = hr2_plan.plan_web_palm(cur, label, palm_bone)
            if r2 is not None:
                result = (r2[0], {**(result[1] if result else {}),
                                  **r2[1]})
        if result is None:
            continue
        new, note = result
        for bone in list(raw):
            if bone not in new:
                groups[bone].remove([v])
        for bone, w in new.items():
            groups[bone].add([v], w, "REPLACE")
        touched.append(v)
        log.append({"vertex": v, "region": label, "note": note,
                    "before": {b: round(w, 4) for b, w in sorted(
                        raw.items(), key=lambda t: -t[1])[:4]},
                    "after": {b: round(w, 4) for b, w in sorted(
                        new.items(), key=lambda t: -t[1])[:4]}})
    mesh.data.update()
    after, w_after = fingerprints(mesh, armature)
    changed = [i for i in w_before if w_before[i] != w_after[i]]
    outside = sorted(set(changed) - set(touched))
    drift = 0.0
    for v in touched:
        drift = max(drift, abs(sum(w_before[v].values())
                               - sum(w_after[v].values())))
    Path(a.out_blend).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out_blend), copy=True)
    identical = {k: before[k] == after[k] for k in before}
    frozen_ids = sorted(set(w_before) - set(touched))
    import hashlib
    fh = hashlib.sha256()
    for v in frozen_ids:
        fh.update(f"{v}:{sorted(w_before[v].items())}".encode())
    fh2 = hashlib.sha256()
    for v in frozen_ids:
        fh2.update(f"{v}:{sorted(w_after[v].items())}".encode())
    report = {
        "input": a.blend, "output": a.out_blend, "mode": a.mode,
        "palm_keep": a.palm_keep, "regions_sha256": regions["content_sha256"],
        "touched_vertices": len(touched),
        "touched_by_region_kind": {},
        "weights_sha256_before": w_sha_before,
        "weights_sha256_after": weights_digest(mesh),
        "identical_fingerprints": identical,
        "all_identical_except_weights": all(identical.values()),
        "weights_changed_outside_touched_set": outside,
        "frozen_vertices": len(frozen_ids),
        "frozen_weights_hash_before": fh.hexdigest(),
        "frozen_weights_hash_after": fh2.hexdigest(),
        "frozen_set_identical": fh.hexdigest() == fh2.hexdigest(),
        "max_raw_weight_sum_drift": round(drift, 9),
        "fingerprints_before": before, "touched": log,
    }
    for entry in log:
        k = entry["region"].split(":")[0]
        report["touched_by_region_kind"][k] = \
            report["touched_by_region_kind"].get(k, 0) + 1
    with open(a.report, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    from blender_scripts.authoring import stage_report as _stage_report
    _extra = json.loads(json.dumps(report, default=str))
    if not isinstance(_extra.get("output"), dict):
        _extra["output_path"] = _extra.pop("output", None)
    _extra.update({
        "script": "blender_scripts/authoring/hand/hr2_weights.py",
        "kind": "hand_weight_candidate", "approval": "UNAPPROVED_DIAGNOSTIC_CANDIDATE",
        "purpose": "weight repair on a touched set; freeze proof = frozen-set weights hash before/after",
        "source": {"path": str(a.blend),
                   "sha256": _stage_report.sha256_of(a.blend)}})
    _stage_report.write_stage_report(a.out_blend, stage="hand hr2_weights", extra=_extra)
    print("<<<HR2W>>>" + json.dumps({k: report[k] for k in (
        "touched_vertices", "touched_by_region_kind",
        "all_identical_except_weights", "frozen_set_identical",
        "weights_changed_outside_touched_set", "max_raw_weight_sum_drift",
        "weights_sha256_after")}) + "<<<END>>>")


if __name__ == "__main__":
    main()
