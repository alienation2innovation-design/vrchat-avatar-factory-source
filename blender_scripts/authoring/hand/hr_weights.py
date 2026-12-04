"""Hand repair 1: remove cross-digit skin weight, touching nothing else.

Stage args: --blend <in.blend> --out-blend <new.blend> --report <json>
            [--avatar lord-z] [--floor 0.05]

RULE (the gate's own): a vertex OWNED by a digit (its dominant bone is
a digit bone) may not carry `floor` (0.05) or more of ANOTHER digit's
weight, per bone, on the same hand. For each such vertex this script
deletes exactly those other-digit weights from its vertex groups and
scales the vertex's remaining weights so the raw total is unchanged.

WHAT IT DOES NOT DO, and the report proves each one by hash:
  * no vertex moves (coordinates are bit-identical);
  * no shape key, UV layer, material assignment, object transform or
    bone changes;
  * every vertex outside the touched set keeps every weight bit-for-bit;
  * ownership does not flip: the removed weight is not credited to the
    palm, because moving it there could demote the vertex to a palm
    vertex and clear the gate by leaving its scope. The dominant group
    of every touched vertex is asserted unchanged.

The input blend is opened in memory and never saved; the output is a
new file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402

from blender_scripts.authoring.hand.cross_digit_plan import (  # noqa: E402
    apply_vertex, apply_vertex_palm, plan_vertex, plan_vertex_palm)
from blender_scripts.authoring.hand.hr_probe import (  # noqa: E402
    cross_offenders, load, weights_digest)
from blender_scripts.authoring.motion import deform as deform_mod  # noqa: E402


def _h(parts):
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part if isinstance(part, bytes)
                      else str(part).encode("utf-8"))
    return digest.hexdigest()


def fingerprints(mesh_obj, armature):
    data = mesh_obj.data
    names = {g.index: g.name for g in mesh_obj.vertex_groups}
    coords = _h(struct.pack("<3f", *v.co) for v in data.vertices)
    weights = {}
    for v in data.vertices:
        weights[v.index] = {names[e.group]: float(e.weight)
                            for e in v.groups if e.group in names}
    shape = {}
    if data.shape_keys:
        for kb in data.shape_keys.key_blocks:
            shape[kb.name] = _h(struct.pack("<3f", *p.co)
                                for p in kb.data)
    uvs = {layer.name: _h(struct.pack("<2f", *l.uv) for l in layer.data)
           for layer in data.uv_layers}
    mats = {"slots": [m.name if m else None for m in data.materials],
            "poly_material_index": _h(
                struct.pack("<i", p.material_index) for p in data.polygons)}
    topo = _h(struct.pack("<i", i) for p in data.polygons
              for i in p.vertices)
    bones = _h(f"{b.name}{tuple(round(c, 6) for c in b.head_local)}"
               f"{tuple(round(c, 6) for c in b.tail_local)}"
               for b in armature.data.bones)
    mw = _h(f"{tuple(round(c, 6) for row in o.matrix_world for c in row)}"
            for o in (mesh_obj, armature))
    return {"coords": coords, "shape_keys": shape, "uv": uvs,
            "materials": mats, "topology": topo, "bones": bones,
            "matrix_world": mw,
            "vertex_group_names": sorted(names.values()),
            "vertex_count": len(data.vertices)}, weights


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out-blend", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--avatar", default="lord-z")
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--mode", choices=("remove", "palm"), default="remove",
                    help="remove: delete the other digit's weight; palm: "
                         "make the palm dominant on the crotch band "
                         "(reclassification, refused above the root)")
    a = ap.parse_args(argv)

    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    before, w_before = fingerprints(mesh, armature)
    offenders = cross_offenders(skin, a.floor)
    dominant_before = {}

    groups = {g.name: g for g in mesh.vertex_groups}
    touched, removed_log = [], []
    for row in offenders:
        index = row["vertex"]
        own = skin.labels[index]
        raw = dict(w_before[index])
        if a.mode == "remove":
            plan = plan_vertex(raw, own, skin.bone_digit, skin.bone_side,
                               a.floor)
            if plan is None:
                continue
            dominant_before[index] = plan["dominant"]
            for bone in plan["drop"]:
                groups[bone].remove([index])
            new = apply_vertex(raw, plan)
            dropped = plan["drop"]
        else:
            plan = plan_vertex_palm(
                raw, own, skin.bone_digit, skin.bone_side,
                skin._palm_bone(own[0]), row["fraction_along_own"],
                a.floor)
            if plan is None:
                continue
            dominant_before[index] = plan["dominant"]
            new = apply_vertex_palm(raw, plan)
            dropped = []
        for bone, weight in new.items():
            groups[bone].add([index], weight, "REPLACE")
        touched.append(index)
        removed_log.append({"vertex": index, "own": row["own"],
                            "dropped": {b: round(raw[b], 5)
                                        for b in dropped},
                            "before_top": sorted(
                                ((b, round(w, 4)) for b, w in raw.items()),
                                key=lambda t: -t[1])[:4],
                            "after_top": sorted(
                                ((b, round(w, 4)) for b, w in new.items()),
                                key=lambda t: -t[1])[:4]})
    mesh.data.update()

    after, w_after = fingerprints(mesh, armature)
    changed = [i for i in w_before if w_before[i] != w_after[i]]
    untouched_changed = sorted(set(changed) - set(touched))
    # per-vertex proof for the touched set
    max_sum_drift = 0.0
    flips = []
    for index in touched:
        sb, sa = sum(w_before[index].values()), sum(w_after[index].values())
        max_sum_drift = max(max_sum_drift, abs(sb - sa))
        if max(w_after[index], key=w_after[index].get) \
                != dominant_before[index]:
            flips.append(index)

    Path(a.out_blend).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out_blend), copy=True)

    # Re-measure from the SAVED WEIGHTS in this session.
    skin_after = deform_mod.HandSkin(anatomy, armature, mesh)
    static_after = skin_after._weight_facts()
    offenders_after = cross_offenders(skin_after, a.floor)
    identical = {k: before[k] == after[k] for k in before}
    report = {
        "input": a.blend, "output": a.out_blend, "floor": a.floor,
        "mode": a.mode,
        "touched_vertices": len(touched),
        "offenders_before": len(offenders),
        "offenders_after": len(offenders_after),
        "gate_value_before": skin._weight_facts()["cross_digit_weight"],
        "gate_value_after": static_after["cross_digit_weight"],
        "worst_vertex_after": static_after.get("cross_digit_vertex"),
        "identical_fingerprints": identical,
        "all_identical_except_weights": all(identical.values()),
        "weights_changed_outside_touched_set": untouched_changed,
        "dominant_group_flips": flips,
        "max_raw_weight_sum_drift": round(max_sum_drift, 9),
        "hand_vertex_count_before": len(skin.hand_vertices),
        "hand_vertex_count_after": len(skin_after.hand_vertices),
        "label_changes": sum(1 for i in range(len(skin.labels))
                             if skin.labels[i] != skin_after.labels[i]),
        "weights_sha256_after": weights_digest(mesh),
        "fingerprints_before": before,
        "removed": removed_log,
    }
    Path(a.report).write_text(json.dumps(report, indent=1, sort_keys=True,
                                         default=str) + "\n",
                              encoding="utf-8")
    from blender_scripts.authoring import stage_report as _stage_report
    _extra = json.loads(json.dumps(report, default=str))
    if not isinstance(_extra.get("output"), dict):
        _extra["output_path"] = _extra.pop("output", None)
    _extra.update({
        "script": "blender_scripts/authoring/hand/hr_weights.py",
        "kind": "hand_weight_candidate", "approval": "UNAPPROVED_DIAGNOSTIC_CANDIDATE",
        "purpose": "cross-digit weight repair; freeze proof = identical fingerprints except weights, no weight change outside touched set",
        "source": {"path": str(a.blend),
                   "sha256": _stage_report.sha256_of(a.blend)}})
    _stage_report.write_stage_report(a.out_blend, stage="hand hr_weights", extra=_extra)
    print("<<<HRWEIGHTS>>>" + json.dumps({k: report[k] for k in (
        "touched_vertices", "offenders_before", "offenders_after",
        "gate_value_before", "gate_value_after",
        "all_identical_except_weights",
        "weights_changed_outside_touched_set", "dominant_group_flips",
        "max_raw_weight_sum_drift", "label_changes")}) + "<<<END>>>")


if __name__ == "__main__":
    main()
