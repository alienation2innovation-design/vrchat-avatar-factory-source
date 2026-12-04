"""fbx_roundtrip synthetic (Blender): a tiny skinned mesh with a shape key exported to FBX and re-imported compares equal; a source with an extra shape key does not."""
import json
import subprocess
from pathlib import Path

import pytest

BLENDER = Path(r"C:\Tools\Blender\4.5.12\blender.exe")
ROOT = Path(__file__).resolve().parents[3]
MAKE = '''
import bpy, json, sys
spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
arm_d = bpy.data.armatures.new("Armature"); arm = bpy.data.objects.new("Armature", arm_d); bpy.context.scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode="EDIT")
b = arm_d.edit_bones.new("Hips"); b.head = (0, 0, 0); b.tail = (0, 0, 0.5); bpy.ops.object.mode_set(mode="OBJECT")
for name in ("Lord_Z_Base_Body", "Lord_Z_Garments"):
    bpy.ops.mesh.primitive_cube_add(size=0.2); o = bpy.context.object; o.name = name
    o.vertex_groups.new(name="Hips").add(list(range(len(o.data.vertices))), 1.0, "REPLACE")
    o.parent = arm; m = o.modifiers.new("Armature", "ARMATURE"); m.object = arm
    o.data.materials.append(bpy.data.materials.new(name + "_m"))
    if name == "Lord_Z_Base_Body":
        o.shape_key_add(name="Basis"); o.shape_key_add(name="vrc.v_aa")
        if spec.get("extra"): o.shape_key_add(name="EXTRA")
bpy.ops.wm.save_as_mainfile(filepath=spec["blend"])
for o in bpy.context.selected_objects: o.select_set(False)
for n in ("Armature", "Lord_Z_Base_Body", "Lord_Z_Garments"): bpy.data.objects[n].select_set(True)
bpy.ops.export_scene.fbx(filepath=spec["fbx"], use_selection=True, object_types={"ARMATURE", "MESH"}, add_leaf_bones=False, bake_anim=False, use_mesh_modifiers=False)
'''


def run(script, spec):
    p = spec["blend"] + ".spec.json"
    Path(p).write_text(json.dumps(spec))
    r = subprocess.run([str(BLENDER), "-b", "--factory-startup", "--python-exit-code", "1", "--python", script, "--", p], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-500:]


@pytest.mark.skipif(not BLENDER.exists(), reason="pinned Blender absent")
def test_roundtrip_matches_and_detects_a_missing_shape_key(tmp_path):
    mk = tmp_path / "mk.py"
    mk.write_text(MAKE)
    blend, fbx = str(tmp_path / "a.blend"), str(tmp_path / "a.fbx")
    run(str(mk), {"blend": blend, "fbx": fbx})
    out = tmp_path / "r.json"
    run(str(ROOT / "tools/phase/fbx_roundtrip.py"), {"blend": blend, "fbx": fbx, "out": str(out), "x": 0})
    assert json.loads(out.read_text())["pass"] is True
    # a source blend with one more shape key than the exported FBX
    blend2 = str(tmp_path / "b.blend")
    run(str(mk), {"blend": blend2, "fbx": str(tmp_path / "b.fbx"), "extra": True})
    out2 = tmp_path / "r2.json"
    run(str(ROOT / "tools/phase/fbx_roundtrip.py"), {"blend": blend2, "fbx": fbx, "out": str(out2)})
    assert json.loads(out2.read_text())["pass"] is False
