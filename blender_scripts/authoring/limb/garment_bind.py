"""Stage c5: bind separate limb garments to the rig by the skin beneath them.

A garment built as its own component (stage c1) carries no weights. It must
follow the limb exactly as the skin under it does -- the forearm's twist
included -- or the skin pokes through in motion. So every garment vertex
takes the weights of the NEAREST BODY FACE, interpolated (Blender's
DataTransfer, vertex groups, POLYINTERP_NEAREST), from the finished body:
the derived hidden skin under the garment is exactly that surface. Groups
are normalised to 1; the garment is parented to the armature and deformed
by an Armature modifier. Nothing on the body changes.

    blender -b --factory-startup --python blender_scripts/authoring/limb/garment_bind.py -- \
        --subject <rigged.blend> --out <dir> --mesh Beeruz_Body --garments LeftForearmCuff,RightForearmCuff

Writes `<out>/rigged.blend` and `<out>/garment_bind.json`; exit 1 on refusal
(a garment missing, or a garment vertex left with no weight).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# a WRITER: it runs only inside the family launcher's owned transaction
# (tools/af/lord_z_replay.run_cli_stage holds the capacity-1 lease)
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402
assert_inherited_transaction('limb_garment_bind')


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    import bpy
    a = _args()
    out = Path(a["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    subject = Path(a["subject"]).resolve()
    rep = {"schema": "af-limb-garment-bind/1", "inputs": {"subject": {"path": subject.as_posix(),
                                                                      "sha256": _sha(subject)}},
           "method": "DataTransfer VGROUP_WEIGHTS, POLYINTERP_NEAREST from the finished body; normalised",
           "refusals": [], "garments": {}}
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get(a.get("mesh") or "Beeruz_Body")
    rig = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if body is None or rig is None:
        raise SystemExit("the subject needs the body mesh and an armature")
    body_before = np.empty(len(body.data.vertices) * 3)
    body.data.vertices.foreach_get("co", body_before)
    for name in [n for n in a["garments"].split(",") if n]:
        g = bpy.data.objects.get(name)
        if g is None:
            rep["refusals"].append("garment %s not in the subject" % name)
            continue
        for vg in list(g.vertex_groups):
            g.vertex_groups.remove(vg)
        for vg in body.vertex_groups:
            g.vertex_groups.new(name=vg.name)
        bpy.context.view_layer.objects.active = g
        for o in bpy.context.selected_objects:
            o.select_set(False)
        g.select_set(True)
        m = g.modifiers.new("af_weights", "DATA_TRANSFER")
        m.object = body
        m.use_vert_data = True
        m.data_types_verts = {"VGROUP_WEIGHTS"}
        m.vert_mapping = "POLYINTERP_NEAREST"
        m.layers_vgroup_select_src = "ALL"
        m.layers_vgroup_select_dst = "NAME"
        bpy.ops.object.modifier_apply(modifier=m.name)
        # normalise and prune empty groups
        me = g.data
        nv = len(me.vertices)
        W = np.zeros((nv, len(g.vertex_groups)))
        for v in me.vertices:
            for ge in v.groups:
                W[v.index, ge.group] = ge.weight
        tot = W.sum(axis=1)
        empty = int((tot <= 1e-9).sum())
        if empty:
            rep["refusals"].append("%s: %d vertices received no weight" % (name, empty))
        Wn = W / np.maximum(tot, 1e-12)[:, None]
        used = np.flatnonzero(Wn.max(axis=0) > 1e-4)
        keep = {g.vertex_groups[i].name for i in used}
        for vg in list(g.vertex_groups):
            if vg.name not in keep:
                g.vertex_groups.remove(vg)
        idx_of = {vg.name: vg.index for vg in g.vertex_groups}
        for j in used:
            gname = body.vertex_groups[j].name
            vg = g.vertex_groups[idx_of[gname]]
            for i in np.flatnonzero(Wn[:, j] > 1e-4):
                vg.add([int(i)], float(Wn[i, j]), "REPLACE")
            zero = np.flatnonzero(Wn[:, j] <= 1e-4)
            if len(zero):
                vg.remove([int(i) for i in zero])
        for mod in [x for x in g.modifiers if x.type == "ARMATURE"]:
            g.modifiers.remove(mod)
        am = g.modifiers.new("Armature", "ARMATURE")
        am.object = rig
        mw = g.matrix_world.copy()
        g.parent = rig
        g.matrix_parent_inverse = rig.matrix_world.inverted()
        g.matrix_world = mw
        dom = {}
        for j in used:
            dom[body.vertex_groups[j].name] = int((Wn.argmax(axis=1) == j).sum())
        rep["garments"][name] = {"vertices": nv, "groups": sorted(keep),
                                 "dominant_group_vertex_counts": dict(sorted(dom.items(), key=lambda kv: -kv[1])),
                                 "unweighted_vertices": empty}
    body_after = np.empty(len(body.data.vertices) * 3)
    body.data.vertices.foreach_get("co", body_after)
    rep["body_unchanged"] = bool(np.array_equal(body_before, body_after))
    if not rep["body_unchanged"]:
        rep["refusals"].append("the body changed")
    if not rep["refusals"]:
        path = out / "rigged.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
        rep["output"] = {"blend": path.as_posix(), "sha256": _sha(path)}
        from blender_scripts.authoring import stage_report
        rep["stage_report"] = str(stage_report.write_stage_report(
            path, stage="limb garment_bind", extra={"garments": a["garments"]}))
    rep["verdict"] = "REFUSED" if rep["refusals"] else "BOUND"
    (out / "garment_bind.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("verdict", "garments", "refusals")}, indent=1))
    return 1 if rep["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
