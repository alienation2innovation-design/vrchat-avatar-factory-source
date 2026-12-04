"""GIVE THE ARM'S TEXTURES NAMES THE FBX SIDECAR CAN KEEP.

The 2.5.5 bake wrote the arm atlas as `basecolor.png`, `normal.png`,
`metallic.png`, `roughness.png` -- the same basenames the approved hand
material already carries from 0.4.3 / 0.8.1. Blender's FBX exporter
copies every referenced image into one `.fbm` folder by basename, so
two `normal.png`s become one file and one material arrives in Unity
wearing the other's map. The 2.8.0 bake was renamed `arms_*` for this
reason; the approved 2.5.5 was baked before that fix and is not
re-baked (its pixels are the approved ones).

This stage copies the four arm images byte for byte to
`<out>/textures/arms_<name>.png`, points the `LB_Beeruz_Arms` image
datablocks at the copies, and changes nothing else: every mesh digest,
every bone, every weight row and every material node graph is proven
identical, and the copied files are hashed against their sources.

    python -m tools.lb_qa lord_z_arm_texture_rebind -- \\
        --subject <rigged.blend> --out <dir> [--material LB_Beeruz_Arms] [--prefix arms_]
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("lord_z_arm_texture_rebind")

from blender_scripts.authoring import lord_z_arm_joint_correction as joint  # noqa: E402

SCHEMA = "af-arm-texture-rebind/1"
STAGE = "lord_z_arm_texture_rebind"
NEWLINE = chr(10)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _refuse(message):
    raise SystemExit("REFUSED: %s" % message)


def main():
    a = _args()
    for k in ("subject", "out"):
        if not a.get(k):
            _refuse("--%s is required" % k)
    subject = Path(a["subject"]).resolve()
    out_dir = Path(a["out"]).resolve()
    blend_out = out_dir / "rigged.blend"
    if blend_out.exists():
        _refuse("%s already exists; a stage directory is written once" % blend_out)
    material_name = a.get("material", "LB_Beeruz_Arms")
    prefix = a.get("prefix", "arms_")
    subject_sha = sha256_of(subject)

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    arm = bpy.data.objects.get(a.get("armature", "Beeruz_Armature"))
    body = bpy.data.objects.get(a.get("mesh", "Beeruz_Body"))
    if arm is None or body is None:
        _refuse("the subject lacks the body mesh or the armature")
    mat = bpy.data.materials.get(material_name)
    if mat is None or not mat.use_nodes:
        _refuse("material %s is absent or has no nodes" % material_name)
    before = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(),
              "bones": joint.bone_snapshot(arm), "rows": joint.weight_rows(body)}

    # every basename every OTHER material references: the collision set
    others = set()
    for m in bpy.data.materials:
        if m is mat or not m.use_nodes:
            continue
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and n.image.filepath:
                others.add(Path(bpy.path.abspath(n.image.filepath)).name.lower())

    tex_dir = out_dir / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in mat.node_tree.nodes:
        if n.type != "TEX_IMAGE" or n.image is None or not n.image.filepath:
            continue
        src = Path(bpy.path.abspath(n.image.filepath))
        if not src.is_file():
            _refuse("image %s points at a file that is not on disk: %s" % (n.image.name, src))
        new_name = src.name if src.name.lower().startswith(prefix.lower()) else prefix + src.name
        dst = tex_dir / new_name
        shutil.copyfile(src, dst)
        if sha256_of(dst) != sha256_of(src):
            _refuse("the copy of %s does not hash like its source" % src.name)
        n.image.filepath = str(dst)
        n.image.reload()
        rows.append({"image": n.image.name, "from": str(src), "to": str(dst), "sha256": sha256_of(dst),
                     "collided_with_another_material": src.name.lower() in others,
                     "size": list(n.image.size)})
    if not rows:
        _refuse("material %s references no image files" % material_name)
    remaining = {Path(r["to"]).name.lower() for r in rows} & others
    if remaining:
        _refuse("basenames still collide after the rename: %s" % sorted(remaining))

    after = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(),
             "bones": joint.bone_snapshot(arm), "rows": joint.weight_rows(body)}
    unchanged = {"meshes": {}, "bones_changed": [], "weight_rows_changed": 0,
                 "material_graph_identical": before["materials"] == after["materials"]}
    refusals = []
    for name, dgs in before["meshes"].items():
        diff = [k for k, val in dgs.items() if after["meshes"].get(name, {}).get(k) != val]
        unchanged["meshes"][name] = "identical" if not diff else diff
        if diff:
            refusals.append("mesh %s changed in %s" % (name, diff))
    for name, dgs in before["bones"].items():
        if float(np.abs(after["bones"][name]["matrix_local"] - dgs["matrix_local"]).max()) > joint.BONE_TOLERANCE:
            unchanged["bones_changed"].append(name)
    for i, r in before["rows"].items():
        if after["rows"][i] != r:
            unchanged["weight_rows_changed"] += 1
    if unchanged["bones_changed"] or unchanged["weight_rows_changed"] or not unchanged["material_graph_identical"]:
        refusals.append("something other than image file paths changed: %s" % unchanged)
    report = {"schema": SCHEMA, "stage": STAGE, "subject": str(subject), "subject_sha256": subject_sha,
              "material": material_name, "prefix": prefix, "images": rows,
              "other_materials_basenames": sorted(others), "unchanged": unchanged, "refusals": refusals}
    if refusals:
        (out_dir / "arm_texture_rebind.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline=NEWLINE)
        _refuse("; ".join(refusals))
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage=STAGE,
        extra={"schema": SCHEMA, "subject": report["subject"], "subject_sha256": subject_sha,
               "images": rows, "unchanged": unchanged}))
    (out_dir / "arm_texture_rebind.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline=NEWLINE)
    print(json.dumps({"images": rows, "unchanged": unchanged}, indent=1, default=float))
    print("<<<ARM_TEXTURE_REBIND_OK>>>")


if __name__ == "__main__":
    main()
