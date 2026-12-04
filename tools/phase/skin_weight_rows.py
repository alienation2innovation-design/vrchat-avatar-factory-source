"""Blender writer (TOPOLOGY_PRESERVING profile): write DECLARED skin-weight rows on named vertices and nothing else, saving a NEW .blend.
The `weight_rows` method of contracts/pipeline/repair-methods.json (item class skin_weights), beside `weight_confine`.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/skin_weight_rows.py -- spec.json
spec = {blend, out_blend, report, body (Lord_Z_Base_Body), armature (Armature),
        rows: {"<vertex id>": {"<group>": weight, ...}, ...}      the complete new row of each named vertex (every other group on that vertex is removed),
        mutable_scope: [{component, data_types: ["weights"], rows: {body: [vertex ids]}}]}

WHY (lord-z, dr-0450/0451, 2026-11-05).  The hand-weight step gave a hand vertex to the digit whose bone chain was nearest in space, so fourteen vertices on the left Middle and Ring fingers are carried by
the neighbouring finger's bone.  The repair is the row each of those vertices should have had (tools/phase/hand_rows.py, from independently established digit membership); this writer applies exactly those
rows.  It computes nothing about WHICH rows or WHAT values: both are declared in the job, reviewable before it runs, and checked after it by two independent readers --
  * here: every named row reads back as declared, the rows sum to 1, no vertex moved, no key, UV, material or topology changed, every other weight row is bit-identical (writer_invariants, region = the
    declared vertices -- never "whatever changed");
  * at the Blender lock: tools/phase/preservation_gate.py recomputes the part-by-part comparison of input and output against the job's mutable_scope.
The file is saved at rest; nothing is posed."""
import json
import os
import sys

import bpy
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from tools.phase import writer_invariants as WI  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: out_blend exists: %s" % spec["out_blend"])
rows = {int(k): {str(g): float(w) for g, w in v.items()} for k, v in (spec.get("rows") or {}).items()}
if not rows:
    raise SystemExit("REFUSED: the job declares no rows")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body = bpy.data.objects[spec.get("body", "Lord_Z_Base_Body")]
arm = bpy.data.objects[spec.get("armature", "Armature")]
me = body.data
n = len(me.vertices)
groups = {vg.name: vg for vg in body.vertex_groups}
for vid, row in sorted(rows.items()):
    if not (0 <= vid < n):
        raise SystemExit("REFUSED: vertex %d is outside the mesh (%d vertices)" % (vid, n))
    if not row or len(row) > 4:
        raise SystemExit("REFUSED: vertex %d: a row needs 1 to 4 influences, got %d" % (vid, len(row)))
    for g, w in row.items():
        if g not in groups or g not in arm.data.bones:
            raise SystemExit("REFUSED: vertex %d: group/bone %s is missing on the body or armature" % (vid, g))
        if not (0.0 < w <= 1.0):
            raise SystemExit("REFUSED: vertex %d: weight %r for %s is not in (0, 1]" % (vid, w, g))
    if abs(sum(row.values()) - 1.0) > 1e-4:
        raise SystemExit("REFUSED: vertex %d: the declared row sums to %.6f, not 1" % (vid, sum(row.values())))
scope = spec.get("mutable_scope") or []
declared = set()
for e in scope:
    if "weights" in (e.get("data_types") or []) and isinstance(e.get("rows"), dict):
        declared.update(int(x) for x in e["rows"].get(body.name, []))
if set(rows) - declared:
    raise SystemExit("REFUSED: rows %s are not named in the job's mutable_scope" % sorted(set(rows) - declared)[:10])

objects_all = [o.name for o in bpy.data.objects if o.type == "MESH"]
before = WI.extract_from_bpy(body.name, *[x for x in objects_all if x != body.name])
before_rows = {}
for vid, row in sorted(rows.items()):
    v = me.vertices[vid]
    before_rows[vid] = {body.vertex_groups[ge.group].name: float(ge.weight) for ge in v.groups}
    for ge in list(v.groups):
        body.vertex_groups[ge.group].remove([vid])
    for g, w in row.items():
        groups[g].add([vid], float(w), "REPLACE")
me.update()
bpy.context.view_layer.update()
readback, wrong = {}, []
for vid, row in sorted(rows.items()):
    got = {body.vertex_groups[ge.group].name: float(ge.weight) for ge in me.vertices[vid].groups}
    readback[vid] = got
    if set(got) != set(row) or any(abs(got[g] - np.float32(row[g])) > 1e-6 for g in row):
        wrong.append(vid)
after = WI.extract_from_bpy(body.name, *[x for x in objects_all if x != body.name])
inv = WI.verify("topology_preserving", before, after, region=np.array(sorted(rows), dtype=np.int64), objects=after.get("objects"))
report = {"profile": "topology_preserving", "body": body.name, "rows_written": len(rows), "vertices": sorted(rows), "before": {str(k): v for k, v in before_rows.items()},
          "written": {str(k): v for k, v in readback.items()}, "readback_mismatch": wrong}
report["invariants"] = inv["report_block"] if isinstance(inv, dict) and "report_block" in inv else inv
json.dump(report, open(spec["report"], "w"), indent=1)
if wrong:
    raise SystemExit("REFUSED: rows %s did not read back as declared" % wrong[:10])
if not (report["invariants"].get("ok") if isinstance(report["invariants"], dict) else False):
    raise SystemExit("REFUSED: invariants failed: %s" % json.dumps(report["invariants"])[:800])
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
print("WEIGHT_ROWS OK", json.dumps({"rows_written": len(rows), "vertices": sorted(rows)}))
