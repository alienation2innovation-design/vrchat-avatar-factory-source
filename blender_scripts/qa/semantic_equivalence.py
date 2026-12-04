"""Are two .blend files THE SAME MODEL? Not the same bytes -- the same model.

    blender --background --factory-startup \
        --python blender_scripts/qa/semantic_equivalence.py -- \
        --a <old.blend> --b <new.blend> --out <report.json>

WHY BYTE EQUALITY IS THE WRONG TEST, established in this repository
before this file existed. `CURRENT-PC-MASTER.json` records it in the
promotion reason for `7fb2dbdbed07`, in these words:

    "IDENTITY IS GEOMETRIC, NOT BYTEWISE. A .blend is NOT
    byte-reproducible: two identical runs differing only in one
    character of the output path produced blends differing in 315,758
    bytes (1.15%) with identical sidecars and identical length. So this
    rebuild does not match the Z5 candidate's bytes and was never
    expected to. It IS the same model: 0.0mm worst vertex delta over
    29,303 vertices, 0.0 worst bone delta over 59 bones, 0 vertex-group
    differences, while both negative controls differ."

That is the standard this file implements and generalises. It is the
right instrument for exactly one question, which is the question a
writer conversion raises: **the lease refactor must change orchestration
ownership, not avatar output.**

WHAT IT COMPARES, and why each one is here rather than assumed:

  topology      counts and connectivity -- a refactor that drops a
                modifier changes these and nothing else might notice
  vertices      worst-case position delta, in millimetres
  armature      bone names, head, tail, roll. Roll is included because
                this repo has already shipped a defect where bone
                DIRECTIONS were rotated and their roll scalars left
                alone, and `region_freeze` was blind to it
  weights       per-vertex group membership and value -- the arms got
                ARMATURE_AUTO and nobody compared
  shape_keys    names AND point positions. 62 blocks store absolute
                positions; a base moved without them snaps back the
                moment an expression fires
  materials     slot names and order
  transforms    object world matrices

A DIFFERENCE IS NOT AUTOMATICALLY A FAILURE -- it is a difference, and
this file reports it with a number. The caller decides. But the default
threshold for a CONTROL-PLANE change is zero, because plumbing has no
business moving a vertex.
"""
import argparse
import hashlib
import json
import pathlib
import sys

import bpy                                        # noqa: F401

#: Below this, two positions are the same position. Deliberately tiny:
#: a control-plane refactor should produce EXACTLY zero, and this exists
#: only to absorb float printing, not real movement.
EPSILON_MM = 1e-6


def _mm(value):
    return round(float(value) * 1000.0, 9)


def _load(path):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)


def _meshes():
    return {o.name: o for o in bpy.data.objects if o.type == "MESH"}


def _armatures():
    return {o.name: o for o in bpy.data.objects if o.type == "ARMATURE"}


def snapshot():
    """Everything worth comparing, read out of the open file."""
    out = {"meshes": {}, "armatures": {}, "objects": {}}

    for name, obj in sorted(_meshes().items()):
        mesh = obj.data
        groups = [g.name for g in obj.vertex_groups]
        verts = [tuple(v.co) for v in mesh.vertices]
        weights = []
        for vertex in mesh.vertices:
            weights.append(sorted(
                (groups[g.group], round(g.weight, 9))
                for g in vertex.groups if g.group < len(groups)))
        keys = {}
        if mesh.shape_keys:
            for block in mesh.shape_keys.key_blocks:
                keys[block.name] = [tuple(p.co) for p in block.data]
        out["meshes"][name] = {
            "vertices": len(mesh.vertices),
            "edges": len(mesh.edges),
            "polygons": len(mesh.polygons),
            "loops": len(mesh.loops),
            "vertex_groups": groups,
            "materials": [m.name if m else None
                          for m in mesh.materials],
            "_verts": verts,
            "_weights": weights,
            "_shape_keys": keys,
        }

    for name, obj in sorted(_armatures().items()):
        bones = {}
        for bone in obj.data.bones:
            bones[bone.name] = {
                "head": tuple(bone.head_local),
                "tail": tuple(bone.tail_local),
                "parent": bone.parent.name if bone.parent else None,
                "matrix": [tuple(row) for row in bone.matrix_local],
            }
        out["armatures"][name] = {"bones": bones, "count": len(bones)}

    for obj in sorted(bpy.data.objects, key=lambda o: o.name):
        out["objects"][obj.name] = {
            "type": obj.type,
            "matrix_world": [tuple(row) for row in obj.matrix_world],
        }
    return out


def _worst_point_delta(a, b):
    worst, index = 0.0, None
    for i, (pa, pb) in enumerate(zip(a, b)):
        delta = max(abs(pa[0] - pb[0]), abs(pa[1] - pb[1]),
                    abs(pa[2] - pb[2]))
        if delta > worst:
            worst, index = delta, i
    return _mm(worst), index


def compare(a, b):
    findings = []

    names_a, names_b = set(a["meshes"]), set(b["meshes"])
    if names_a != names_b:
        findings.append({"kind": "mesh_set", "only_in_a":
                         sorted(names_a - names_b), "only_in_b":
                         sorted(names_b - names_a)})

    worst_vertex, worst_key = 0.0, 0.0
    for name in sorted(names_a & names_b):
        ma, mb = a["meshes"][name], b["meshes"][name]
        for field in ("vertices", "edges", "polygons", "loops"):
            if ma[field] != mb[field]:
                findings.append({"kind": "topology", "mesh": name,
                                 "field": field, "a": ma[field],
                                 "b": mb[field]})
        if ma["vertex_groups"] != mb["vertex_groups"]:
            findings.append({"kind": "vertex_groups", "mesh": name,
                             "a": len(ma["vertex_groups"]),
                             "b": len(mb["vertex_groups"])})
        if ma["materials"] != mb["materials"]:
            findings.append({"kind": "materials", "mesh": name,
                             "a": ma["materials"], "b": mb["materials"]})

        if ma["vertices"] == mb["vertices"]:
            delta, index = _worst_point_delta(ma["_verts"], mb["_verts"])
            worst_vertex = max(worst_vertex, delta)
            if delta > EPSILON_MM:
                findings.append({"kind": "vertex_position", "mesh": name,
                                 "worst_mm": delta, "at_index": index})
            if ma["_weights"] != mb["_weights"]:
                differing = sum(1 for wa, wb in
                                zip(ma["_weights"], mb["_weights"])
                                if wa != wb)
                findings.append({"kind": "weights", "mesh": name,
                                 "differing_vertices": differing})

        keys_a, keys_b = set(ma["_shape_keys"]), set(mb["_shape_keys"])
        if keys_a != keys_b:
            findings.append({"kind": "shape_key_set", "mesh": name,
                             "only_in_a": sorted(keys_a - keys_b),
                             "only_in_b": sorted(keys_b - keys_a)})
        for key in sorted(keys_a & keys_b):
            pa, pb = ma["_shape_keys"][key], mb["_shape_keys"][key]
            if len(pa) != len(pb):
                findings.append({"kind": "shape_key_length", "mesh": name,
                                 "key": key, "a": len(pa), "b": len(pb)})
                continue
            delta, index = _worst_point_delta(pa, pb)
            worst_key = max(worst_key, delta)
            if delta > EPSILON_MM:
                findings.append({"kind": "shape_key_position",
                                 "mesh": name, "key": key,
                                 "worst_mm": delta, "at_index": index})

    arms_a, arms_b = set(a["armatures"]), set(b["armatures"])
    if arms_a != arms_b:
        findings.append({"kind": "armature_set",
                         "only_in_a": sorted(arms_a - arms_b),
                         "only_in_b": sorted(arms_b - arms_a)})
    worst_bone = 0.0
    for name in sorted(arms_a & arms_b):
        ba, bb = a["armatures"][name]["bones"], b["armatures"][name]["bones"]
        if set(ba) != set(bb):
            findings.append({"kind": "bone_set", "armature": name,
                             "only_in_a": sorted(set(ba) - set(bb)),
                             "only_in_b": sorted(set(bb) - set(ba))})
        for bone in sorted(set(ba) & set(bb)):
            for field in ("head", "tail"):
                delta, _ = _worst_point_delta([ba[bone][field]],
                                              [bb[bone][field]])
                worst_bone = max(worst_bone, delta)
                if delta > EPSILON_MM:
                    findings.append({"kind": "bone_position",
                                     "armature": name, "bone": bone,
                                     "field": field, "worst_mm": delta})
            if ba[bone]["parent"] != bb[bone]["parent"]:
                findings.append({"kind": "bone_parent", "bone": bone})
            # THE ROLL CHECK. `region_freeze` is blind to a rest-frame
            # twist: bone DIRECTIONS can rotate while roll scalars stay,
            # and vertex positions alone never see it.
            if ba[bone]["matrix"] != bb[bone]["matrix"]:
                findings.append({"kind": "bone_matrix", "armature": name,
                                 "bone": bone,
                                 "why": "rest frame differs even where "
                                        "head and tail agree -- this is "
                                        "the roll/twist class region_"
                                        "freeze cannot see"})

    objs_a, objs_b = set(a["objects"]), set(b["objects"])
    if objs_a != objs_b:
        findings.append({"kind": "object_set",
                         "only_in_a": sorted(objs_a - objs_b),
                         "only_in_b": sorted(objs_b - objs_a)})
    for name in sorted(objs_a & objs_b):
        if a["objects"][name] != b["objects"][name]:
            findings.append({"kind": "transform", "object": name})

    return {
        "equivalent": not findings,
        "worst_vertex_delta_mm": worst_vertex,
        "worst_shape_key_delta_mm": worst_key,
        "worst_bone_delta_mm": worst_bone,
        "finding_count": len(findings),
        "findings": findings[:200],
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    rest = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    args = ap.parse_args(rest)

    _load(args.a)
    snap_a = snapshot()
    _load(args.b)
    snap_b = snapshot()

    result = compare(snap_a, snap_b)
    doc = {
        "schema": "af-semantic-equivalence/1",
        "what": ("whether two .blend files are THE SAME MODEL. A .blend "
                 "is not byte-reproducible -- two identical runs "
                 "differing only in one character of the output path "
                 "produced blends differing by 315,758 bytes -- so byte "
                 "equality is the wrong test and this is the right one."),
        "a": {"path": args.a,
              "sha256": hashlib.sha256(
                  pathlib.Path(args.a).read_bytes()).hexdigest()},
        "b": {"path": args.b,
              "sha256": hashlib.sha256(
                  pathlib.Path(args.b).read_bytes()).hexdigest()},
        "epsilon_mm": EPSILON_MM,
        "verdict": "EQUIVALENT" if result["equivalent"] else "DIFFERENT",
    }
    doc.update(result)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8", newline="\n")
    sys.stderr.write(
        f"semantic equivalence: {doc['verdict']} "
        f"({result['finding_count']} findings) -> {out}\n")
    return 0 if result["equivalent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
