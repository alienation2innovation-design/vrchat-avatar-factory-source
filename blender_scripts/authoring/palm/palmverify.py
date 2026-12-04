"""The strengthened freeze for a DISPLACING palm candidate.

    blender --background --factory-startup --python palmverify.py -- \
        --before <base.blend> --after <cand.blend> \
        --record <author-record.json> --out freeze.json

WHY THIS EXISTS BESIDE `region_freeze.py` RATHER THAN INSTEAD OF IT.
`region_freeze` answers one question -- did anything move that has no
skinning path to the bones the edit touched -- and it answers it well.
It cannot answer four others that this candidate has to clear, and the
lineage says why each of them matters:

  * **all 62 shape key blocks intact, and each one moved BY THE SAME
    OFFSET.** `c16_arm_silhouette` wrote only `vertices[i].co` and had no
    second loop, so its correction landed on the shape nothing reads.
    A displacing candidate that moves the base mesh and leaves the Basis
    behind renders as if nothing happened; one that moves the Basis and
    leaves the 61 deltas behind changes every expression. Both are
    silent. This checks each block separately.
  * **base mesh still equals Basis.** Z5 repaired a 3,059-vertex,
    13.388 mm divergence between them and the repair has to survive.
  * **every other object untouched.** The teeth, tongue and both eyes are
    separate objects and a per-object check passes trivially for them, so
    they are compared explicitly rather than assumed.
  * **the skeleton untouched, bit for bit.** The arch is SHELL-ONLY by
    contract and no bone head may move; ruling 5's thumb solve and the
    whole spread question both stand on bone positions this lane must
    not have disturbed.

AND ONE MORE, WHICH IS THE ONE THIS SUBJECT MAKES EASY TO GET WRONG.
`verify_freeze`'s normals check is scoped to IMMUTABLE and its count is
a CEILING -- the loop breaks at `max_identities`, so 64 once meant 82.
A displacement field that is zero on one side of a region boundary and
full on the other turns shading normals WITHOUT MOVING ANYTHING, because
a vertex normal is the average of its faces. `z10-arm-author` paid 69
turned normals for 0.000 mm of displacement. So turned normals are
counted here in full, split into those on a vertex the field moved
(expected: a moved vertex's faces change) and those on a vertex it did
not (a boundary artefact, and the number that matters).

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION. Exits through `os._exit`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
except ImportError:                               # pragma: no cover
    bpy = None

from blender_scripts.authoring.hand import handgeom as hg  # noqa: E402
from blender_scripts.authoring.motion import region_contract as rc  # noqa: E402

#: `region_contract.IMMUTABLE_MAX_DISPLACEMENT_MM`, quoted so this
#: instrument and the shared freeze cannot disagree about what "did not
#: move" means. NOT re-chosen, NOT relaxed.
MOVE_EPS_MM = rc.IMMUTABLE_MAX_DISPLACEMENT_MM

#: `region_contract.SHAPEKEY_MAX_DELTA_MM`, likewise quoted.
KEY_EPS_MM = rc.SHAPEKEY_MAX_DELTA_MM

#: Cosine of the angle at which a shading normal counts as TURNED. 1e-6
#: of cosine is about 0.08 degrees; anything smaller is float noise on a
#: normalised float32 vector, not a turn.
NORMAL_EPS = 1e-6


def capture(path):                                # pragma: no cover
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=path)
    out = {"meshes": {}, "armatures": {}}
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            me = ob.data
            keys = me.shape_keys
            out["meshes"][ob.name] = {
                "co": [tuple(v.co) for v in me.vertices],
                "normal": [tuple(v.normal) for v in me.vertices],
                "polygons": len(me.polygons),
                "edges": len(me.edges),
                "blocks": ({k: [tuple(d.co) for d in kb.data]
                            for k, kb in keys.key_blocks.items()}
                           if keys else {}),
                "block_names": (list(keys.key_blocks.keys()) if keys else []),
                "groups": len(ob.vertex_groups),
                "uv_layers": [lay.name for lay in me.uv_layers],
            }
        elif ob.type == "ARMATURE":
            out["armatures"][ob.name] = {
                b.name: {"head": tuple(b.head_local),
                         "tail": tuple(b.tail_local)}
                for b in ob.data.bones}
    return out


def loose_count(mesh_name):                       # pragma: no cover
    me = bpy.data.objects[mesh_name].data
    used = set()
    for e in me.edges:
        used.update(e.vertices)
    return len(me.vertices) - len(used)


def non_manifold_edges(mesh_name):                # pragma: no cover
    me = bpy.data.objects[mesh_name].data
    counts = {}
    for p in me.polygons:
        vs = list(p.vertices)
        for i in range(len(vs)):
            a, b = vs[i], vs[(i + 1) % len(vs)]
            counts[(min(a, b), max(a, b))] = counts.get(
                (min(a, b), max(a, b)), 0) + 1
    return sum(1 for c in counts.values() if c != 2)


def compare(before, after, authored_ids):         # pragma: no cover
    authored = set(authored_ids)
    gates, detail = {}, {}

    names_b = set(before["meshes"])
    names_a = set(after["meshes"])
    gates["same_objects"] = {
        "verdict": "PASS" if names_b == names_a else "FAIL",
        "only_before": sorted(names_b - names_a),
        "only_after": sorted(names_a - names_b)}

    for name in sorted(names_b & names_a):
        b, a = before["meshes"][name], after["meshes"][name]
        row = {"vertices_before": len(b["co"]), "vertices_after": len(a["co"])}
        if len(b["co"]) != len(a["co"]):
            row["verdict"] = "UNMEASURED"
            row["why"] = "vertex count changed; index pairing is meaningless"
            detail[name] = row
            continue
        moved, worst, worst_i = 0, 0.0, None
        for i, (p, q) in enumerate(zip(b["co"], a["co"])):
            d = hg.dist(p, q) * 1000.0
            if d > MOVE_EPS_MM:
                moved += 1
                if d > worst:
                    worst, worst_i = d, i
        row.update({"moved": moved, "worst_mm": round(worst, 6),
                    "worst_vertex": worst_i,
                    "moved_outside_authored": sorted(
                        {i for i, (p, q) in enumerate(zip(b["co"], a["co"]))
                         if hg.dist(p, q) * 1000.0 > MOVE_EPS_MM
                         and i not in authored})[:20]})
        row["verdict"] = "PASS" if not row["moved_outside_authored"] else "FAIL"

        # shading normals, counted IN FULL and split
        turned_moved, turned_frozen, frozen_ids = 0, 0, []
        for i, (nb, na) in enumerate(zip(b["normal"], a["normal"])):
            if abs(hg.dot(nb, na) - 1.0) > NORMAL_EPS:
                if i in authored:
                    turned_moved += 1
                else:
                    turned_frozen += 1
                    if len(frozen_ids) < 20:
                        frozen_ids.append(i)
        row["normals_turned_on_authored"] = turned_moved
        row["normals_turned_on_frozen"] = turned_frozen
        row["normals_turned_on_frozen_first"] = frozen_ids
        row["normals_count_is_a_ceiling"] = False

        # shape keys, one block at a time
        if b["block_names"] or a["block_names"]:
            same = b["block_names"] == a["block_names"]
            per_block = {}
            for k in a["block_names"]:
                if k not in b["blocks"]:
                    per_block[k] = {"verdict": "FAIL", "why": "new block"}
                    continue
                bb, aa = b["blocks"][k], a["blocks"][k]
                off_bad, worst_off = 0, 0.0
                for i in range(len(aa)):
                    want = (bb[i] if i not in authored
                            else tuple(bb[i][c] + (a["co"][i][c]
                                                   - b["co"][i][c])
                                       for c in range(3)))
                    d = hg.dist(want, aa[i]) * 1000.0
                    if d > KEY_EPS_MM:
                        off_bad += 1
                        worst_off = max(worst_off, d)
                per_block[k] = {
                    "verdict": "PASS" if off_bad == 0 else "FAIL",
                    "vertices_off_expected_offset": off_bad,
                    "worst_mm": round(worst_off, 6)}
            row["shape_keys"] = {
                "blocks_before": len(b["block_names"]),
                "blocks_after": len(a["block_names"]),
                "names_identical": same,
                "per_block_failures": sorted(
                    k for k, v in per_block.items() if v["verdict"] != "PASS"),
                "worst_mm": round(max(
                    (v.get("worst_mm", 0.0) for v in per_block.values()),
                    default=0.0), 6)}
            basis = a["blocks"].get("Basis")
            if basis is not None:
                bad, worst_b = 0, 0.0
                for i in range(len(basis)):
                    d = hg.dist(basis[i], a["co"][i]) * 1000.0
                    if d > MOVE_EPS_MM:
                        bad += 1
                        worst_b = max(worst_b, d)
                row["base_mesh_equals_basis"] = {
                    "verdict": "PASS" if bad == 0 else "FAIL",
                    "vertices_differing": bad,
                    "worst_mm": round(worst_b, 6)}
        row["uv_layers_identical"] = b["uv_layers"] == a["uv_layers"]
        row["vertex_groups_identical"] = b["groups"] == a["groups"]
        row["polygons_identical"] = b["polygons"] == a["polygons"]
        row["edges_identical"] = b["edges"] == a["edges"]
        detail[name] = row

    bone_bad = []
    for arm, bones_b in before["armatures"].items():
        bones_a = after["armatures"].get(arm, {})
        for bn, hb in bones_b.items():
            ha = bones_a.get(bn)
            if ha is None or ha["head"] != hb["head"] or ha["tail"] != hb["tail"]:
                bone_bad.append(bn)
    gates["skeleton_bit_identical"] = {
        "verdict": "PASS" if not bone_bad else "FAIL",
        "bones_compared": sum(len(v) for v in before["armatures"].values()),
        "bones_differing": bone_bad[:20]}

    return gates, detail


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--record", required=True)
    ap.add_argument("--out", required=True)
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    with open(args.record, encoding="utf-8") as fh:
        record = json.load(fh)
    authored = record["authored_vertex_ids"]

    before = capture(args.before)
    after = capture(args.after)
    loose_after = {n: loose_count(n) for n in after["meshes"]}
    nm_after = {n: non_manifold_edges(n) for n in after["meshes"]}
    before2 = capture(args.before)
    loose_before = {n: loose_count(n) for n in before2["meshes"]}
    nm_before = {n: non_manifold_edges(n) for n in before2["meshes"]}

    gates, detail = compare(before, after, authored)
    gates["loose_vertices_not_worsened"] = {
        "verdict": "PASS" if all(loose_after[n] <= loose_before.get(n, 0)
                                 for n in loose_after) else "FAIL",
        "before": loose_before, "after": loose_after}
    gates["manifold_not_worsened"] = {
        "verdict": "PASS" if all(nm_after[n] <= nm_before.get(n, 0)
                                 for n in nm_after) else "FAIL",
        "before": nm_before, "after": nm_after}

    verdicts = [g["verdict"] for g in gates.values()]
    verdicts += [r.get("verdict", "UNMEASURED") for r in detail.values()]
    for r in detail.values():
        for key in ("shape_keys", "base_mesh_equals_basis"):
            sub = r.get(key)
            if isinstance(sub, dict) and "verdict" in sub:
                verdicts.append(sub["verdict"])
            elif key == "shape_keys" and isinstance(sub, dict):
                verdicts.append("FAIL" if sub["per_block_failures"] else "PASS")

    if "UNMEASURED" in verdicts:
        overall = "UNMEASURED"
    elif "FAIL" in verdicts:
        overall = "FAIL"
    else:
        overall = "PASS"

    rec = {"schema": "af-palm-freeze/1",
           "candidate": record.get("candidate"),
           "before": args.before, "after": args.after,
           "authored_vertex_count": len(authored),
           "move_eps_mm": MOVE_EPS_MM,
           "shapekey_eps_mm": KEY_EPS_MM,
           "gates": gates, "meshes": detail,
           "verdict": overall}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print("PALM_VERIFY", record.get("candidate"), overall)
    return 0


if __name__ == "__main__":                        # pragma: no cover
    try:
        _rc = main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc)
