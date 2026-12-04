"""SHOW A SAVED VERSION ITSELF beside the unchanged original: the three candidate objects are read from the saved file on DISK and placed in the session (display offset
only).  Nothing is rebuilt from a recipe, so what is shown is the saved file's own geometry, weights, shape keys, bones and materials; the saved file is only read and
the opened working copy is never saved.  Any earlier in-session candidate objects are removed first.
ARGS: version=<saved version, e.g. v013>"""
import hashlib
NS = globals()
OUT = D / "candidate"
version = str(ARGS["version"])
blend = OUT / ("lord-z-arm-a-%s_NOT_APPLIED.blend" % version)
man = json.loads((OUT / "deps" / version / "MANIFEST.json").read_text())
sha = hashlib.sha256(blend.read_bytes()).hexdigest()
assert sha == man["candidate_sha256"], "the file on disk is not the recorded %s" % version
NAMES = ["ARM_A_Armature", "ARM_A_Body", "ARM_A_Garments"]
for o in [o for o in bpy.data.objects if o.name.startswith("ARM_A_")]:
    bpy.data.objects.remove(o, do_unlink=True)
for coll in (bpy.data.meshes, bpy.data.armatures):
    for d_ in [d_ for d_ in coll if d_.name.startswith("ARM_A_") and d_.users == 0]:
        coll.remove(d_)
with bpy.data.libraries.load(str(blend), link=False) as (s_, d_):
    d_.objects = list(NAMES)
got = dict(zip(NAMES, d_.objects))
assert all(got[n] is not None and got[n].name == n for n in NAMES), "object names collided: %s" % [o.name if o else None for o in got.values()]
for o in got.values():
    bpy.context.scene.collection.objects.link(o)
arm = got["ARM_A_Armature"]
for n in NAMES[1:]:
    assert got[n].parent is arm and all(m.object is arm for m in got[n].modifiers if m.type == "ARMATURE"), "the loaded meshes do not follow the loaded armature"
OFFX = 2.8
arm.location = (OFFX, 0.0, 0.0)
for pb in arm.pose.bones:
    pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0); pb.scale = (1, 1, 1)
for n in NAMES[1:]:
    if got[n].data.shape_keys:
        for kb in got[n].data.shape_keys.key_blocks[1:]:
            kb.value = 0.0
NS.update(ARM_A_OFFSET=(OFFX, 0.0, 0.0), ARM_A_LABEL="candidate %s | objects LOADED FROM THE SAVED FILE %s" % (version, sha[:12]), ARM_A_TAG=version)
(OUT / ("loaded_saved_%s_%s.json" % (version, STATE.get("session", "session")))).write_text(json.dumps({"schema": "lead-arm-candidate-loaded-saved/1", "version": version, "file": str(blend), "sha256": sha,
    "objects": NAMES, "display_offset_m": [OFFX, 0, 0], "note": "objects read from the saved file; display offset and neutral pose only"}, indent=1))
