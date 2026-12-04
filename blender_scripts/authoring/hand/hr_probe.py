"""Hand-repair probe (READ ONLY): what mixes digit weights, where, and
what the thumb rig looks like per side.

Stage args: --blend <path> --out <json> [--avatar lord-z]
Opens the blend in memory and never saves it.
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

from blender_scripts.authoring.motion import common as motion_common  # noqa: E402
from blender_scripts.authoring.motion import deform as deform_mod  # noqa: E402


def load(blend, avatar):
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    anatomy = motion_common.Anatomy.load(avatar, REPO_ROOT)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    assert len(arms) == 1, len(arms)
    mesh = deform_mod.body_mesh()
    return anatomy, arms[0], mesh, deform_mod.HandSkin(anatomy, arms[0], mesh)


def weights_digest(mesh_obj):
    """sha256 over every vertex's (group, weight rounded to 1e-7)."""
    import hashlib
    names = {g.index: g.name for g in mesh_obj.vertex_groups}
    digest = hashlib.sha256()
    for v in mesh_obj.data.vertices:
        row = sorted((names[e.group], round(float(e.weight), 7))
                     for e in v.groups if e.group in names)
        digest.update(f"{v.index}:{row}".encode("utf-8"))
    return digest.hexdigest()


def cross_offenders(skin, floor=0.05):
    rows = []
    for index in skin.hand_vertices:
        own = skin.labels[index]
        mix = {}
        for bone, weight in skin.influences[index]:
            if weight < deform_mod.WEIGHT_FLOOR:
                continue
            key = skin.bone_digit.get(bone)
            side = skin.bone_side.get(bone)
            if key is not None and key != own and side == own[0]:
                mix[f"{key[0]}:{key[1]}"] = round(
                    mix.get(f"{key[0]}:{key[1]}", 0.0) + weight, 5)
        total = sum(mix.values())
        if total >= floor:
            axis = skin.digit_axis.get(own)
            frac = None
            if axis:
                frac = round((skin.rest[index] - axis[0]).dot(axis[1])
                             / axis[2], 4)
            rows.append({
                "vertex": index, "own": f"{own[0]}:{own[1]}",
                "cross_total": round(total, 5), "mix": mix,
                "fraction_along_own": frac,
                "co_mm": [round(c * 1000, 2) for c in skin.rest[index]],
                "weights": [(b, round(w, 4))
                            for b, w in skin.influences[index][:6]],
                "neighbours_owner": sorted({
                    f"{skin.labels[n][0]}:{skin.labels[n][1]}"
                    if skin.labels[n] else "palm/None"
                    for n in skin.neighbours.get(index, ())})})
    return rows


def thumb_rig(armature, anatomy):
    out = {}
    for side in anatomy.sides:
        for digit in ("Thumb",):
            if digit not in anatomy.digits_on(side):
                continue
            for joint in anatomy.joints(digit):
                name = anatomy.bone(side, digit, joint)
                bone = armature.data.bones.get(name)
                if bone is None:
                    continue
                m = bone.matrix_local
                out[name] = {
                    "head_mm": [round(c * 1000, 3) for c in bone.head_local],
                    "tail_mm": [round(c * 1000, 3) for c in bone.tail_local],
                    "length_mm": round(bone.length * 1000, 3),
                    "x_axis": [round(c, 4) for c in m.col[0][:3]],
                    "y_axis": [round(c, 4) for c in m.col[1][:3]],
                    "z_axis": [round(c, 4) for c in m.col[2][:3]],
                    "parent": bone.parent.name if bone.parent else None}
    return out


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--avatar", default="lord-z")
    a = ap.parse_args(argv)
    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    rows = cross_offenders(skin)
    pairs = {}
    for r in rows:
        for other in r["mix"]:
            k = f"{r['own']} <- {other}"
            pairs[k] = pairs.get(k, 0) + 1
    base = skin.measure(at_rest=True)
    result = {
        "blend": a.blend, "mesh": mesh.name,
        "vertices": len(mesh.data.vertices),
        "hand_vertices": len(skin.hand_vertices),
        "digits": sorted({f"{k[0]}:{k[1]}" for k in skin.digit_axis}),
        "weights_sha256": weights_digest(mesh),
        "offenders_ge_0.05": len(rows),
        "pair_counts": dict(sorted(pairs.items())),
        "worst": sorted(rows, key=lambda r: -r["cross_total"])[:25],
        "all_offenders": rows,
        "static": skin._weight_facts(),
        "rest_measure_bridge": {k: base.get(k) for k in (
            "bridge_faces", "bridge_triangles_measured",
            "bridge_signed_fraction", "degenerate_faces")},
        "thumb_rig": thumb_rig(armature, anatomy),
    }
    Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True)
                           + "\n", encoding="utf-8")
    print("<<<HRPROBE>>>" + json.dumps({
        k: result[k] for k in ("offenders_ge_0.05", "pair_counts",
                               "static", "rest_measure_bridge")}) + "<<<END>>>")


if __name__ == "__main__":
    main()
